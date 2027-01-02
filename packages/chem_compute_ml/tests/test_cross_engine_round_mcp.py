"""Optional CPU integration: generated clusters, real LJ energies, no external jobs.

One budget unit buys one parent evaluated twice. ASE checks OpenMM's implementation
of the same potential, not a second label, another fidelity or a stability claim.
"""

import math
import random
from pathlib import Path

import pytest
from chem_compute_core.runtime_support import JsonDict
from chem_compute_ml.matrix_regression import digest
from packages.chem_compute_ml.tests.test_acquisition_continuation import Invoke
from packages.chem_compute_ml.tests.test_acquisition_continuation import workflow as workflow
from packages.chem_compute_ml.tests.test_grouped_csv_mcp import _write
from packages.chem_compute_ml.tests.test_grouped_parity_mcp import _save


def _positions(shape, n, spacing):
    if shape == "chain":
        return [[j * spacing, 0., 0.] for j in range(n)]
    radius = spacing / (2 * math.sin(math.pi / n))
    return [[radius * math.cos(j * math.tau / n), radius * math.sin(j * math.tau / n), 0.] for j in range(n)]


@pytest.mark.parametrize("element,shape,sigma,epsilon,objective,budget", [
    ("Ar", "ring", 3.4, .0103, "minimize", 2),
    ("Ne", "chain", 2.8, .0031, "maximize", 1),
])
def test_paired_budget_and_fixed_holdout(
    workflow: tuple[Path, Invoke, Invoke, Invoke], element, shape, sigma, epsilon, objective, budget,
):
    om = pytest.importorskip("openmm")
    ase = pytest.importorskip("ase")
    pytest.importorskip("sklearn")
    from ase.calculators.lj import LennardJones

    project, ml, _, _ = workflow
    root = project / shape
    root.mkdir()
    kj_mol = ase.units.mol / ase.units.kJ
    method = dict(element=element, sigma_A=sigma, epsilon_eV=epsilon, platform="Reference",
                  potential="unshifted LJ, no cutoff", openmm=om.version.full_version)
    _save(root / "method.json", method)
    target = dict(name="energy", unit="eV", source="OpenMM-LJ-" + digest(method))
    rows, geometries = {}, {}
    sizes = list(range(4, 46))
    random.Random(17).shuffle(sizes)
    for i, n in enumerate(sizes):
        key = f"{element}{n}"
        spacing = (3.2 + 1.6 * ((i * 13) % 42) / 41) * (sigma / 3.4)
        xyz = _positions(shape, n, spacing)
        geometries[key] = dict(element=element, xyz_angstrom=xyz)
        split = "candidate" if i < 7 else "test" if i < 13 else "calibration" if i < 19 else "train"
        rows[key] = dict(
            sample_id=key, parent_id=key, material_id=key, rotation_group=key, task_id="OpenMM-" + key,
            source_sha256=digest(geometries[key]), element=element, species=element, split=split,
            reference="isolated_atoms_at_infinity", settings_hash=digest(method), size=n, size_unit="1",
            spacing=math.dist(xyz[0], xyz[1]), spacing_unit="angstrom", energy="", energy_unit="eV",
        )

    def measure(key, paired):
        row = rows[key]
        assert row["energy"] == "" and digest(geometries[key]) == row["source_sha256"]
        xyz = geometries[key]["xyz_angstrom"]
        atoms = ase.Atoms([element] * len(xyz), positions=xyz)
        system = om.System()
        force = om.NonbondedForce()
        force.setNonbondedMethod(force.NoCutoff)
        for mass in atoms.get_masses():
            system.addParticle(float(mass))
            force.addParticle(0., sigma / 10, epsilon * kj_mol)
        system.addForce(force)
        context = om.Context(system, om.VerletIntegrator(.001), om.Platform.getPlatformByName("Reference"))
        context.setPositions(xyz * om.unit.angstrom)
        state = context.getState(getEnergy=True, getPositions=True)
        energy = state.getPotentialEnergy().value_in_unit(om.unit.kilojoule_per_mole) / kj_mol
        raw = dict(task=row["task_id"], source=row["source_sha256"], method=row["settings_hash"],
                   state=om.XmlSerializer.serialize(state))
        if paired:
            # All pairs are inside the unswitched region; avoid ASE's default energy shift.
            cutoff = float(atoms.get_all_distances().max()) + 1
            atoms.calc = LennardJones(epsilon=epsilon, sigma=sigma, ro=cutoff, rc=cutoff + 1, smooth=True)
            raw.update(ase_version=ase.__version__, ase_ev=atoms.get_potential_energy())
            assert raw["ase_ev"] == pytest.approx(energy, abs=1e-9)
        _save(root / f"{key}.json", raw)
        row["energy"] = energy

    for key, row in rows.items():
        if row["split"] != "candidate":
            measure(key, False)
    held = {k: r["energy"] for k, r in rows.items() if r["split"] == "test"}

    def run(tag: str, remaining: int) -> JsonDict:
        request = dict(
            operation="grouped_regression_v1", seed=17, trees=64, folds=5, coverage=.8,
            compare_baselines=True, export_model=True, target=target,
            features=[dict(name=k, unit=u, source="geometry") for k, u in (("spacing", "angstrom"), ("size", "1"))],
            rows=dict(csv_path=str(root / f"{tag}.csv"), include_candidates=True),
        )
        _write(request, list(rows.values()))
        result = ml(request)
        saved = _save(root / f"{tag}.json", result)
        fit = result["receipt"]
        training = {k: r["energy"] for k, r in rows.items() if r["split"] == "train"}
        assert {r["sample_id"]: r["label"] for r in fit["predictions"]} == training
        assert len(held) == fit["test_group_validation"]["groups"] == 6 and not held.keys() & training.keys()
        assert {r["sample_id"]: r["label"] for r in fit["calibration"]["tests"]} == held
        parity = ml(dict(operation="grouped_parity_v1", scope="independent_test", **saved))["receipt"]
        assert parity["overall"]["model"]["group_mae"] == pytest.approx(fit["test_group_validation"]["group_mae"])
        follow = dict(objective=objective, budget=remaining, outside="explore")
        pool = dict(request["rows"])
        del pool["include_candidates"]
        replay = ml(dict(
            operation="predict_grouped_v1", artifact=saved, expected_sha256=fit["artifact_sha256"],
            candidates=dict(**pool, target=target, from_training_table=True, follow_up=follow),
        ))["receipt"]
        plan = replay["candidate_table"]["follow_up"]
        assert plan["pool_sha256"] == pool["expected_file_sha256"]
        assert plan["plan_sha256"] == digest({k: v for k, v in plan.items() if k != "plan_sha256"})
        sign = 1 if objective == "minimize" else -1
        order = sorted(replay["predictions"], key=lambda x: (sign * x["prediction"], x["sample_id"]))
        assert plan["review_sample_ids"] == [r["sample_id"] for r in order[:remaining]]
        _save(root / f"{tag}-plan.json", plan)
        return plan

    first = run("before", budget)
    assert first["status"] == "review_only" and len({s["parent_id"] for s in first["selected"]}) == budget
    for pick in first["selected"]:
        key = pick["sample_id"]
        assert rows[key]["split"] == "candidate"
        assert all(rows[key][k] == pick[k] for k in ("task_id", "source_sha256", "material_id", "parent_id"))
        measure(key, True)
        rows[key]["split"] = "train"
    last = run("after", budget - len(first["selected"]))
    assert last["status"] == "budget_exhausted" and not last["selected"]
