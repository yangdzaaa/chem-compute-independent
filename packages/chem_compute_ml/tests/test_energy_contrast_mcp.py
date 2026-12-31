"""Paired branch energies are diagnostics, not an electrochemical activity ranking."""

from pathlib import Path
from statistics import fmean

import pytest
from chem_compute_core.runtime_support import JsonDict
from chem_compute_ml.matrix_regression import digest
from packages.chem_compute_ml.tests.test_acquisition_continuation import workflow as workflow
from packages.chem_compute_ml.tests.test_acquisition_round_budget import Invoke


def _panel() -> JsonDict:
    subjects: list[JsonDict] = []
    layers: list[JsonDict] = []
    for i in range(12):
        key = f"s{i:02}"
        subjects.append(dict(
            sample_id=key, material_id=f"m{i}", task_id=key, rotation_group=key, parent_id=f"p{i//2}",
            source_sha256=digest(key), values=[0.1 * i], split="train" if i < 6 else
            "calibration" if i < 8 else "test",
        ))
    for j, branch in enumerate(("A", "B")):
        records = []
        for i, subject in enumerate(subjects):
            if i == 10 and j:
                continue
            sid = subject["sample_id"]
            records.append(dict(
                sample_id=sid, label=(0.4, 0.3)[j] if i == 8 else 0.7 + i * .03 + j * (i * .02 - .15),
                reaction_context=dict(facet="111", site="top" if j and i == 7 else "bridge",
                                      conditions="fixture-condition-1", stoichiometric_basis="fixture-per-event"),
                label_evidence=dict(kind="dft", method="fixture", unit="eV", artifact_sha256=digest([sid, branch]),
                                    observation_id=branch + sid),
            ))
        layers.append(dict(
            key=branch, fidelity="fixture", settings_hash="fixture-setup", reference="common-initial-state",
            target=dict(name="path"+branch, unit="eV", source="synthetic"), energy_kind="activation_energy",
            observations=list(reversed(records)) if j else records,
        ))
    return dict(operation="sparse_multiobjective_v1", subjects=subjects, seed=4, trees=4,
                features=[dict(name="site_distance", source="synthetic", unit="Å")], layers=layers,
                energy_contrast=dict(left="A", right="B", degeneracy_ev=.1))


def test_shared_material_oof_and_test_energy_contrast(
    workflow: tuple[Path, Invoke, Invoke, Invoke],
) -> None:
    _, ml, _, _ = workflow
    data = _panel()
    response = ml(data)
    assert response["status"] == "ok", str(response)[:400]
    receipt = response["receipt"]
    assert receipt["observed_pareto_ranks"] == {} and receipt["expansion"]["decision"] == "hold"
    result = receipt["energy_contrast"]
    assert result["excluded"] == {"s07": ["site_mismatch"], "s10": ["missing:B"]}
    rows = result["rows"]
    assert rows["s06"]["unscored"] == "reserved_calibration"
    assert rows["s08"]["label"] == .1
    assert rows["s08"]["observed_direction"] == "unresolved"
    assert rows["s11"]["label"] == pytest.approx(-.07)
    assert rows["s00"]["observed_direction"] == "right_lower"
    assert rows["s00"]["fold"] == rows["s01"]["fold"]
    assert result["oof"]["count"] == 6 and result["test"]["count"] == 3
    for part in ("oof", "test"):
        a, b = [{r["sample_id"]: r for r in receipt["layers"][k][part + "_predictions"]} for k in ("A", "B")]
        for sid in a.keys() & b.keys():
            point = rows[sid]
            for field in ("prediction", "ridge_prediction", "baseline_prediction", "label"):
                assert point[field] == pytest.approx(a[sid][field] - b[sid][field])
            assert point["residual"] == pytest.approx(point["prediction"] - point["label"])
    errors = [abs(rows[s]["residual"]) for s in ("s08", "s09", "s11")]
    assert result["test"]["macro_mae"] == pytest.approx(fmean([fmean(errors[:2]), errors[2]]))
    data["layers"][0]["observations"][8]["label"] += 3
    changed = ml(data)["receipt"]["energy_contrast"]
    assert changed["oof"] == result["oof"] and changed["test"] != result["test"]
    assert changed["rows"]["s08"]["prediction"] == rows["s08"]["prediction"]


def test_incompatible_reference_and_incomplete_context_cannot_pair(
    workflow: tuple[Path, Invoke, Invoke, Invoke],
) -> None:
    _, ml, _, _ = workflow
    panel = _panel()
    a, b = panel["layers"]
    b.update(reference="different", energy_kind="reaction_energy")
    receipt = ml(panel)["receipt"]
    assert receipt["joint_test"]["independent_groups"] == 0
    result = receipt["energy_contrast"]
    assert result["status"] == "no_compatible_pairs"
    assert not result["rows"] and result["test"]["count"] == 0
    assert set(result["incompatibilities"]) == {"reference_mismatch", "missing_or_different_energy_kind"}
    b.update(reference=a["reference"], energy_kind=a["energy_kind"])
    a["observations"][0].pop("reaction_context")
    a["observations"][1]["reaction_context"]["stoichiometric_basis"] = "two-events"
    a["observations"][2]["reaction_context"]["conditions"] = "fixture-condition-2"
    result = ml(panel)["receipt"]["energy_contrast"]
    for key, reason in zip(["s00", "s01", "s02"],
                           ["missing_reaction_context", "stoichiometric_basis_mismatch", "conditions_mismatch"],
                           strict=True):
        assert result["excluded"][key] == [reason] and key not in result["rows"]
