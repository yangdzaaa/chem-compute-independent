"""Cross-check a single native result independently of the producer's cache."""

from copy import deepcopy

import pytest
from chem_compute_ops.molecular_native_batch import batch


@pytest.fixture
def run():
    axes = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
    grid = dict(originBohr=[0, 0, 0], axesBohr=axes, dimensions=[2, 2, 2])
    source = dict(path="water.molden", charge=0, charge_tolerance=1e-5, norm_tolerance=0.05,
                  charge_method="hirshfeld", grid=grid, orbital_ids=["restricted:4"], quality={})
    field = dict(grid=dict(origin=[0, 0, 0], axes=axes, dimensions=[2, 2, 2]),
                 atoms=[dict(sourceIndex=i, atomicNumber=z) for i, z in enumerate((8, 1, 1), 1)],
                 valuesBinary=[0.125] * 8)
    results = dict(
        wavefunction=dict(unit="e", method="hirshfeld", sourceRevision="a" * 64,
                          atoms=[dict(sourceIndex=i, element=el, value=q)
                                 for i, (el, q) in enumerate([("O", -0.4), ("H", 0.2), ("H", 0.2)], 1)]),
        orbitals=[dict(orbital=dict(id="restricted:4"), grid=grid, values=[1.0] + [0.0] * 7)],
        interaction=dict(method="rdg", fields=dict(rdg=field),
                         mapping=dict(field, function="sign-lambda2-rho", valueUnit="a.u.")),
    )

    def exercise(family=None, mutate=None, *, parameters=None):
        class Service:
            def _source(self, path):
                return b"source", "a" * 64

            def _wavefunction(self, request, *, source_snapshot):
                kind = request["family"]
                doc = dict(analysis_id=kind, source_sha256=source_snapshot[1], family=kind,
                           status="analyzed", result=deepcopy(results[kind]))
                if kind == family:
                    mutate(doc)
                return dict(status="ok", result=doc, analysis_reused=True)

        return batch(Service(), dict(resources={}, parameters=parameters or dict(sources=[source])))

    return exercise


def test_valid_integrals_retain_the_source_and_are_not_scientific_qualification(run):
    result = run()
    row, = result["rows"]
    assert row["status"] == "consistent" and not result["scientifically_qualified"]
    assert row["checks"][0]["total_e"] == 0
    assert row["checks"][1]["norms"] == {"restricted:4": 1.0}
    assert row["checks"][2]["grid_points"] == 8 and result["reused_checks"] == 3


@pytest.mark.parametrize(("family", "mutate", "reason"), [
    ("wavefunction", lambda d: d.update(family="surface"), "native_analysis_mismatch"),
    ("wavefunction", lambda d: d.update(status="failed"), "native_analysis_mismatch"),
    ("wavefunction", lambda d: d["result"].update(method="mulliken"), "charge_method_mismatch"),
    ("wavefunction", lambda d: d["result"].update(sourceRevision="stale"), "source_changed"),
    ("wavefunction", lambda d: d["result"]["atoms"][0].update(value=float("inf")), "nonfinite_atomic_charge"),
    ("wavefunction", lambda d: d["result"]["atoms"].reverse(), "charge_atom_indices_not_in_source_order"),
    ("wavefunction", lambda d: d["result"].update(unit="C"), "charge_sum_mismatch"),
    ("orbitals", lambda d: d["result"].extend(d["result"]), "duplicate_orbital_result"),
    ("orbitals", lambda d: d["result"][0]["grid"].update(originBohr=[1, 1, 1]), "orbital_grid_request_mismatch"),
    ("orbitals", lambda d: d["result"][0]["grid"].update(axesBohr=[[1]]), "invalid_orbital_grid"),
    ("orbitals", lambda d: d["result"][0]["grid"]["axesBohr"][1].__setitem__(1, float("nan")), "invalid_orbital_grid"),
    ("orbitals", lambda d: d["result"][0].update(values=[1e300] * 8), "invalid_orbital_grid"),
    ("orbitals", lambda d: d["result"][0].update(values=[0] * 8), "orbital_grid_norm_mismatch"),
    ("interaction", lambda d: d["result"].update(stamp={"sourceRevision": "stale"}), "source_changed"),
    ("interaction", lambda d: d["result"]["mapping"].update(grid={}), "rdg_mapping_mismatch"),
    ("interaction", lambda d: d["result"]["mapping"].update(valuesBinary=[]), "invalid_rdg_grid"),
    ("interaction", lambda d: d["result"]["mapping"]["grid"].update(dimensions=[8]), "invalid_rdg_grid"),
    ("interaction", lambda d: d["result"]["mapping"]["atoms"][1].update(atomicNumber=7), "charge_field_atom_mismatch"),
])
def test_inconsistent_native_results_are_isolated_per_check(run, family, mutate, reason):
    row, = run(family, mutate)["rows"]
    check = next(item for item in row["checks"] if item["family"] == family)
    assert row["status"] == "incomplete"
    assert check["status"] == "blocked" and check["reason"] == reason
    if family == "wavefunction":
        assert row["checks"][2]["reason"] == "charge_atoms_required_for_rdg_atom_mapping"
    else:
        assert row["checks"][0]["status"] == "consistent"
