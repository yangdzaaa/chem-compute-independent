"""Read back an isolated external CPU potential on a pinned held-out page."""

import io
from collections.abc import Callable
from copy import deepcopy
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.lj import LennardJones
from ase.io import read, write
from chem_compute_core.runtime_support import JsonDict
from chem_compute_ml.mlp_fitting_data import digest
from packages.chem_compute_core.tests._mcp_test_helpers import skill_example
from packages.chem_compute_ml.tests.test_mlp_indexed_extxyz import _server
from packages.chem_compute_ml.tests.test_mlp_workflow import _dataset_frame


def _potential(epsilon: float) -> LennardJones:
    calculator: Callable[..., LennardJones] = LennardJones
    return calculator(epsilon=epsilon, sigma=2., rc=5.)


def _labels() -> list[JsonDict]:
    make: Callable[[int], JsonDict] = _dataset_frame
    rows: list[JsonDict] = []
    for i, distance in enumerate((2.4, 2.2, 2.3, 2.6)):
        row = make(i)
        positions = [[0., 0., 0.], [distance, 0., 0.]]
        if i == 3:
            positions.append([.5, 2.35, .2])
        atoms = Atoms("Ar" + str(len(positions)), positions=positions, cell=[12]*3, pbc=True)
        atoms.calc = _potential(.1)
        row["geometry"].update(
            positions_angstrom=positions, species=["Ar"] * len(positions), cell_angstrom=atoms.cell.array.tolist(),
        )
        row["source"]["method_ref"] = "synthetic-LJ"
        energy: Callable[[], float] = atoms.get_potential_energy
        forces: Callable[[], np.ndarray] = atoms.get_forces
        stress: Callable[[], np.ndarray] = atoms.get_stress
        row.update(
            split="test" if i else "train", energy=energy(),
            forces=forces().tolist(), stress=stress().tolist(),
            stress_sign="tensile_positive", stress_unit="eV/angstrom^3",
        )
        if i == 2:
            row["parent_id"] = rows[1]["parent_id"]
        rows.append(row)
    return rows


def _score(path: Path, text: str, epsilon: float, columns: str) -> JsonDict:
    images = read(io.StringIO(text), format="extxyz", index=":")
    for atoms in images:
        atoms.calc = _potential(epsilon)
        if columns == "MACE":
            # Exercise the MACE column convention with analytic predictions, not neural inference.
            atoms.info.update(MACE_energy=atoms.get_potential_energy(), MACE_stress=atoms.get_stress(voigt=False))
            atoms.new_array("MACE_forces", atoms.get_forces())
            atoms.calc = None
        else:
            atoms.get_potential_energy()
    write(path, images[::-1], format="extxyz")
    return dict(
        path=str(path), sha256=sha256(path.read_bytes()).hexdigest(),
        model_sha256=digest(["ASE-LJ", epsilon, 2., 5.]), columns=columns,
        energy_kind="total_energy", energy_reference="fixed",
    )


def test_transferred_holdout_report(tmp_path: Path) -> None:
    labels = _labels()
    with _server(tmp_path) as ml:
        dataset = ml(dict(operation="revise_dataset", frames=dict(inline=labels)))
        assert "receipt" in dataset, dataset
        template = skill_example(
            "chem-ml-real-compute-runbook", "mlp_read_receipt", case="mace_dataset_partition", reference="methods.md",
        )["request"]
        template.update(receipt=dataset["receipt"], dataset_split="test", section="dataset_prediction_extxyz")
        page = ml(template)["value"]
        assert not page["labels_included"] and page["total"] == 3 and page["next_offset"] is None
        text = page["extxyz"]
        assert "REF_" not in text and "energy=" not in text and "forces:" not in text
        assert sha256(text.encode()).hexdigest() == page["extxyz_sha256"]
        assert ml(dict(template, dataset_split="train"))["status"] == "blocked"
        query = skill_example(
            "chem-ml-real-compute-runbook", "mlp_read_receipt", case="transferred-holdout", reference="methods.md",
        )["request"]
        path = tmp_path / "predictions.extxyz"
        query.update(
            receipt=dataset["receipt"],
            predictions=_score(path, text, .09, "MACE"),
            baseline=_score(tmp_path / "baseline.extxyz", text, .05, "ase"),
        )
        result = ml(query)
        assert "value" in result, str(result)[:500]
        value = result["value"]
        assert not value["independent_validation"] and not value["model_executed"]
        assert not any("frame" in item for item in value["items"])
        forces = np.concatenate([row["forces"] for row in labels[1:]])
        energy = [row["energy"] / len(row["forces"]) for row in labels[1:]]
        stress = [row["stress"] for row in labels[1:]]
        for name, scale in (("predictions", .1), ("baseline", .5)):
            report = value["reports"][name]
            metrics = report["metrics"]["test"]["overall"]
            assert report["groups"] == 2 and report["scope_status"] == "descriptive"
            assert metrics["frames"] == 3 and report["stress_reference_frames"] == 3
            assert metrics["energy_rmse_ev_per_atom"] == pytest.approx(scale * np.sqrt(np.mean(np.square(energy))))
            assert metrics["force_component_rmse_ev_per_angstrom"] == pytest.approx(
                scale * np.sqrt(np.mean(np.square(forces))), abs=1e-8,
            )
            assert metrics["stress_component_rmse_ev_per_angstrom3"] == pytest.approx(
                scale * np.sqrt(np.mean(np.square(stress))), abs=1e-9,
            )
            for row in report["records"]:
                assert row["support"] == "unverified"
                i = int(row["frame_id"].split("-")[1]) - 1
                assert row["energy_error_ev_per_atom"] == pytest.approx(-scale * energy[i])
        assert value["rmse_delta"]["stress_complete"]
        assert value["rmse_delta"]["force_component_rmse_ev_per_angstrom"] < 0
        bad = deepcopy(query)
        bad["predictions"]["energy_reference"] = "different"
        assert ml(bad)["code"] == "prediction_context_mismatch"
        original = path.read_bytes()
        path.write_bytes(original + b"\n")
        assert ml(query)["code"] == "mlp_source_digest_mismatch"
        images = read(io.StringIO(original.decode()), format="extxyz", index=":")

        assert isinstance(images, list)

        def replace(rows: list[Atoms]) -> JsonDict:
            write(path, rows, format="extxyz")
            query["predictions"]["sha256"] = sha256(path.read_bytes()).hexdigest()
            return ml(query)

        assert replace(images[:-1])["code"] == "extxyz_frame_count_mismatch"
        assert replace([images[0], images[0], images[2]])["code"] == "prediction_page_label_mismatch"
        wrong = deepcopy(images)
        wrong[0].positions[0, 0] += .001
        assert replace(wrong)["code"] == "prediction_ordered_geometry_mismatch"
        images[0].info["frame_id"] = "different"
        assert replace(images)["code"] == "prediction_context_mismatch"
        del images[0].info["frame_id"]
        del images[0].info["MACE_stress"]
        assert replace(images)["value"]["rmse_delta"]["stress_component_rmse_ev_per_angstrom3"] is None
        del images[0].arrays["MACE_forces"]
        assert replace(images)["code"] == "missing_extxyz_prediction"
