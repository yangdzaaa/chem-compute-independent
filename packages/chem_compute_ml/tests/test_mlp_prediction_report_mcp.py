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
            atoms.new_array("MACE_forces", atoms.get_forces(apply_constraint=False))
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
        assert "charge=0" in text and "multiplicity=1" in text
        assert text.count("label_status=unlabeled") == page["total"]
        assert page["reference_context"] == dict(
            energy_kind="total_energy", energy_reference="fixed", method_ref="synthetic-LJ",
            electronic_state=dict(charge=0, multiplicity=1),
        )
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
        # A pinned ASE prediction has both result channels, but is not a
        # new reference. Also cover older files retaining only label_digest.
        for legacy in (False, True):
            predicted = tmp_path / "baseline.extxyz"
            if legacy:
                predicted = tmp_path / "old.extxyz"
                old = (tmp_path / "baseline.extxyz").read_text()
                predicted.write_text(old.replace("label_status=unlabeled ", ""))
            pin = sha256(predicted.read_bytes()).hexdigest()
            bindings = []
            for index, frame in enumerate(reversed(labels[1:])):
                source = dict(frame["source"], source_ref=predicted.name,
                              source_sha256=pin, source_frame_index=index)
                bindings.append(dict(
                    frame_id=frame["frame_id"], parent_id=frame["parent_id"],
                    trajectory_id=frame["trajectory_id"], split="test", source=source,
                ))
            incoming = dict(path=str(predicted), sha256=pin, bindings=bindings)
            denied = ml(dict(operation="revise_dataset", frames=dict(ase_labels=[incoming])))
            assert denied["code"] == "extxyz_label_provenance_mismatch"
        assert value["reference_context"] == page["reference_context"]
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
        images[0].info["multiplicity"] = 3
        assert replace(images)["code"] == "extxyz_electronic_state_mismatch"
        images[0].info["multiplicity"] = 1
        images[0].info["frame_id"] = "different"
        assert replace(images)["code"] == "prediction_context_mismatch"
        del images[0].info["frame_id"]
        del images[0].info["MACE_stress"]
        assert replace(images)["value"]["rmse_delta"]["stress_component_rmse_ev_per_angstrom3"] is None
        del images[0].arrays["MACE_forces"]
        assert replace(images)["code"] == "missing_extxyz_prediction"


def test_entire_split_report_rejoins_mother_trajectory(tmp_path: Path) -> None:
    from packages.chem_compute_ml.tests.test_mlp_indexed_extxyz import _revision, _trajectory

    file = _trajectory(tmp_path / "test.extxyz", split="test")
    labels = file.pop("bindings")
    file["select_by_source_index"] = True
    with _server(tmp_path) as ml:
        head = ml(_revision(dict(file, bindings=labels[:128])))
        dataset = ml(_revision(dict(file, bindings=labels[128:]), previous=head["receipt"]))
        base = dict(operation="inspect", receipt=dataset["receipt"], dataset_split="test")
        chunks: list[str] = []
        ids: list[str] = []
        for offset in range(0, 141, 16):
            page = ml(dict(base, section="dataset_prediction_extxyz", offset=offset))["value"]
            chunks.append(page["extxyz"])
            ids.extend(item["frame_id"] for item in page["items"])
        assert len(set(ids)) == 141 and len(chunks) == 9
        text = "".join(chunks)
        path = tmp_path / "all.extxyz"
        query = dict(
            base, section="dataset_prediction_summary",
            predictions=dict(_score(path, text, .09, "MACE"), energy_reference="zero"),
            baseline=dict(_score(tmp_path / "base.extxyz", text, .04, "ase"), energy_reference="zero"),
        )
        result = ml(query)
        assert "value" in result, str(result)[:500]
        value = result["value"]
        assert value["reference_context"]["electronic_state"] is None
        assert value["scope"] == "entire_split" and value["total"] == 141 and "items" not in value
        report = value["reports"]["predictions"]
        assert report["groups"] == 1 and report["scope_status"] == "single_group_descriptive_only"
        assert "records" not in report
        metrics = report["metrics"]["test"]["overall"]
        assert metrics["frames"] == 141
        predictions = read(path, index=":")
        assert isinstance(predictions, list)
        # Independent reference in prediction-file order, not dataset order.
        indices = np.asarray([int(name.split("-")[1]) for name in ids[::-1]])
        error = (np.asarray([a.info["MACE_energy"] for a in predictions]) + .02 * indices) / 2
        pooled = np.sqrt(np.mean(error ** 2))
        assert metrics["energy_rmse_ev_per_atom"] == pytest.approx(pooled)
        assert pooled != pytest.approx(np.mean([
            np.sqrt(np.mean(error[::-1][i:i+16] ** 2)) for i in range(0, 141, 16)
        ]))
        worst = report["largest_absolute_errors"]["energy_error_ev_per_atom"]
        index = int(np.argmax(np.abs(error)))
        assert worst["split_index"] == 140 - index and worst["value"] == pytest.approx(error[index])
        page = ml(dict(base, section="dataset_export", offset=worst["split_index"], limit=1))["value"]
        assert page["items"][0]["frame_id"] == worst["frame_id"] == f"step-{indices[index]}"
        assert page["items"][0]["label_sha256"] == worst["label_sha256"]
        assert value["rmse_delta"]["stress_complete"]
        def partition(source: JsonDict, count: int) -> list[JsonDict]:
            # Independently returned files: neither the original export pages nor adjacent rows.
            rows = read(source["path"], index=":")
            parts = []
            for j in range(count):
                piece = tmp_path / f"{source['columns']}-{j}.extxyz"
                write(piece, rows[j::count], format="extxyz")
                parts.append(dict(source, path=str(piece), sha256=sha256(piece.read_bytes()).hexdigest()))
            return parts[::-1]

        pieces = partition(query["predictions"], 9)
        bases = partition(query["baseline"], 3)
        batched = skill_example(
            "chem-ml-real-compute-runbook", "mlp_read_receipt", case="pooled-holdout", reference="methods.md",
        )["request"]
        batched.update(receipt=dataset["receipt"], predictions=pieces, baseline=bases)
        joined = ml(batched)
        assert "value" in joined, str(joined)[:500]
        pooled_report = joined["value"]["reports"]["predictions"]
        assert pooled_report["groups"] == 1 and pooled_report["metrics"] == report["metrics"]
        assert joined["value"]["rmse_delta"] == value["rmse_delta"]
        assert pooled_report["prediction_file_sha256s"] == [piece["sha256"] for piece in pieces]
        origin = pooled_report["largest_absolute_errors"]["energy_error_ev_per_atom"]["prediction_location"]
        assert origin["file_index"] == 8 - index % 9 and origin["file_frame_index"] == index // 9
        missing = ml(dict(batched, predictions=pieces[:-1]))
        assert missing["code"] == "missing_prediction_labels" and "value" not in missing
        assert missing["detail"]["count"] == 16 and missing["detail"]["examples"][0]["frame_id"] == ids[5]
        repeated = ml(dict(batched, baseline=[*bases, bases[0]]))
        assert repeated["code"] == "duplicate_prediction_label"
        assert repeated["detail"]["role"] == "baseline" and repeated["detail"]["file_index"] == 3
        assert repeated["detail"]["first"]["file_index"] == 0
        mixed = [dict(pieces[0], model_sha256="a" * 64), *pieces[1:]]
        assert ml(dict(batched, predictions=mixed))["code"] == "prediction_file_context_mismatch"
        piece = Path(pieces[0]["path"])
        images = read(piece, index=":")
        assert isinstance(images, list)
        images[2].info["split"] = "validation"
        write(piece, images, format="extxyz")
        pieces[0]["sha256"] = sha256(piece.read_bytes()).hexdigest()
        wrong_partition = ml(batched)
        assert wrong_partition["code"] == "prediction_label_outside_split"
        assert wrong_partition["detail"]["file_frame_index"] == 2
        del images[2].info["split"]
        images[2].info["label_digest"] = "sha256:" + "a" * 64
        write(piece, images, format="extxyz")
        assert ml(batched)["code"] == "mlp_source_digest_mismatch"
        pieces[0]["sha256"] = sha256(piece.read_bytes()).hexdigest()
        misplaced = ml(batched)
        assert misplaced["code"] == "prediction_label_outside_split"
        assert misplaced["detail"]["file_index"] == 0 and misplaced["detail"]["file_frame_index"] == 2
        # An otherwise valid stream split inside one frame must not be stitched together.
        first, tail = path.read_bytes().rstrip().rsplit(b"\n", 1)
        torn = []
        for i, chunk in enumerate((first + b"\n", tail + b"\n")):
            path_part = tmp_path / f"partial-{i}.extxyz"
            path_part.write_bytes(chunk)
            torn.append(dict(query["predictions"], path=str(path_part), sha256=sha256(chunk).hexdigest()))
        broken = ml(dict(query, predictions=torn))
        assert broken["code"] == "truncated_extxyz_frame" and broken["detail"]["file_index"] == 0
        assert ml(dict(query, offset=16))["status"] == "blocked"
        assert ml(dict(query, section="dataset_prediction_errors"))["code"] == "extxyz_frame_count_mismatch"
        short = dict(_score(path, chunks[0], .09, "MACE"), energy_reference="zero")
        assert ml(dict(query, predictions=short))["code"] == "extxyz_frame_count_mismatch"


def test_force_peak_is_not_worst_frame_rmse_and_review_table_reopens_geometry(tmp_path: Path) -> None:
    import csv

    labels = _labels()
    mapped = labels[-1]
    labels[1]["cartesian_move_mask"] = [[False] * 3] * 2
    mapped["cartesian_move_mask"] = [[False] * 3, [True, False, False], [True] * 3]
    mapped.update(frame_id="=1+1", label_to_geometry=[2, 0, 1], force_species=["Ar"] * 3)
    reference = np.asarray(mapped["forces"])
    mapped["forces"] = reference[[2, 0, 1]].tolist()
    with _server(tmp_path) as ml:
        dataset = ml(dict(operation="revise_dataset", frames=dict(inline=labels)))
        base = dict(operation="inspect", receipt=dataset["receipt"], dataset_split="test")
        page = ml(dict(base, section="dataset_prediction_extxyz"))["value"]
        path = tmp_path / "predicted.extxyz"
        predictions = _score(path, page["extxyz"], .1, "MACE")
        images = read(path, index=":")
        assert isinstance(images, list)
        by_label = {"sha256:" + item["label_sha256"]: item["frame_id"] for item in page["items"]}
        for image in images:
            target = by_label[image.info["label_digest"]]
            if target == mapped["frame_id"]:
                image.arrays["MACE_forces"][1] += [1., 2., 2.]
                image.info["MACE_energy"] -= .6
                del image.info["MACE_stress"]
            if target == labels[1]["frame_id"]:
                image.arrays["MACE_forces"][:, 0] += [2., -2.]
        write(path, images, format="extxyz")
        predictions["sha256"] = sha256(path.read_bytes()).hexdigest()
        query = dict(base, section="dataset_prediction_summary", predictions=[predictions],
                     baseline=_score(tmp_path / "baseline.extxyz", page["extxyz"], .04, "ase"))
        compact = ml(query)["value"]
        assert "export" not in compact
        report = compact["reports"]["predictions"]
        worst = report["largest_absolute_errors"]
        assert worst["force_rmse_ev_per_angstrom"]["frame_id"] == labels[1]["frame_id"]
        maximum = worst["max_force_vector_error_ev_per_angstrom"]
        assert maximum["frame_id"] == mapped["frame_id"] and maximum["value"] == pytest.approx(3.)
        movable = worst["max_movable_force_vector_error_ev_per_angstrom"]
        assert movable["frame_id"] == mapped["frame_id"] and movable["value"] == pytest.approx(1.)
        assert movable["peak_atom"]["stored_force_index"] == 2
        np.testing.assert_allclose(movable["peak_atom"]["movable_error_ev_per_angstrom"], [1, 0, 0])
        assert all(report["movable_force_scope"][k] == 1 for k in ("evaluated", "all_fixed", "unrecorded"))
        atom = maximum["peak_atom"]
        assert atom["geometry_atom_index"] == 1 and atom["stored_force_index"] == 2
        np.testing.assert_allclose(atom["error_ev_per_angstrom"], [1, 2, 2], atol=1e-8)
        np.testing.assert_allclose(atom["reference_ev_per_angstrom"], reference[1])
        assert atom["element"] == "Ar" and atom["position_angstrom"] == mapped["geometry"]["positions_angstrom"][1]
        restored = ml(report["geometry_request"])["value"]
        original = next(row for row in restored["items"] if row["label_sha256"] == maximum["label_sha256"])
        assert original["frame"]["geometry"] == mapped["geometry"]
        value = ml(dict(query, export_format="csv"))["value"]
        export = value["export"]
        assert sha256(export["content"].encode()).hexdigest() == export["sha256"]
        rows = list(csv.DictReader(io.StringIO(export["content"])))
        assert len(rows) == 6 and [r["frame_id"] for r in rows[:3]] == [r["frame_id"] for r in rows[3:]]
        peak = rows[maximum["split_index"]]
        assert peak["frame_id"] == "id:=1+1" and peak["stress_rmse_ev_per_angstrom3"] == ""
        assert peak["prediction_file_sha256"] == "sha256:" + predictions["sha256"]
        assert float(peak["energy_error_ev_per_atom"]) == pytest.approx(-.2)
        assert float(peak["error_ev_per_angstrom_z"]) == pytest.approx(2.)
        assert float(peak["force_rmse_ev_per_angstrom"]) == pytest.approx(1.)

        # Reuse the reviewed geometry IDs to export an unlabelled diagnostic
        # subset. A selection offset is not a split index or prediction offset.
        blind = dict(report["geometry_request"], section="dataset_prediction_extxyz")
        checked = ml(blind)["value"]
        assert [item["frame_id"] for item in checked["items"]] == blind["frame_ids"]
        assert not checked["labels_included"] and "REF_" not in checked["extxyz"]
        ids = [item["frame_id"] for item in page["items"]]
        selected = [ids[2], ids[0]]
        blind.update(frame_ids=selected)
        subset = ml(blind)["value"]
        assert [item["split_index"] for item in subset["items"]] == [2, 0]
        # _score reverses the exported order.
        second = _score(tmp_path / "selected.extxyz", subset["extxyz"], .09, "ase")
        score = dict(blind, section="dataset_prediction_errors", predictions=second, export_format="csv")
        errors = ml(score)["value"]
        assert errors["scope"] == "selected_frame_ids" and errors["total"] == 2
        assert not errors["independent_validation"] and not errors["model_executed"]
        review = list(csv.DictReader(io.StringIO(errors["export"]["content"])))
        assert [r["frame_id"] for r in review] == ["id:" + key for key in selected]
        assert [r["split_index"] for r in review] == ["2", "0"]
        assert [r["prediction_file_frame_index"] for r in review] == ["1", "0"]
        assert ml(dict(score, section="dataset_prediction_summary"))["status"] == "blocked"
        assert ml(dict(score, frame_ids=ids[1:]))["code"] == "prediction_page_label_mismatch"
        # A train row after the displayed page is still outside the holdout.
        assert ml(dict(blind, frame_ids=[ids[1], labels[0]["frame_id"]], limit=1))["code"] == (
            "mlp_dataset_frame_wrong_split"
        )
        assert ml(dict(blind, dataset_split="train", frame_ids=[labels[0]["frame_id"]]))["status"] == "blocked"


def test_reopen_saved_evaluation_without_fitting_or_loading_weights(tmp_path: Path) -> None:
    """Use the production evaluator with LJ and synthetic receipt envelopes. No neural training."""
    from typing import Any

    from chem_compute_ml.mlp_fitting import _evaluate
    from chem_compute_ml.mlp_fitting_data import MlpLabeledFrame, canonical_labels
    from chem_compute_ml.mlp_workflow import _receipt_bytes

    labels = _labels()
    labels[0]["split"] = "validation"
    canonical: Callable[..., Any] = canonical_labels
    evaluate: Callable[..., JsonDict] = _evaluate
    encode: Callable[..., bytes] = _receipt_bytes
    frames = [MlpLabeledFrame.model_validate(row) for row in reversed(labels)]
    targets = [(frame, canonical(frame)) for frame in frames]

    def save(operation: str, report: JsonDict) -> JsonDict:
        raw = encode(report, operation=operation, request_sha256=digest(["synthetic", operation]))
        path = tmp_path / f"{operation}.json"
        path.write_bytes(raw)
        return dict(evaluation_receipt=dict(path=str(path), sha256=sha256(raw).hexdigest()))

    with _server(tmp_path) as ml:
        dataset = ml(dict(operation="revise_dataset", frames=dict(inline=labels)))
        parsed = evaluate(_potential(.09), targets)
        model = {"fixture": "ASE-LJ", "epsilon": .04}
        before = evaluate(_potential(.04), targets)
        saved = dict(parsed, model_sha256=digest(["ASE-LJ", .09]))
        # Scores are not evidence: recompute from recorded predictions and pinned labels.
        saved["metrics"] = {}
        saved["records"][0]["force_rmse_ev_per_angstrom"] = 1000.
        query = skill_example(
            "chem-ml-real-compute-runbook", "mlp_read_receipt", case="saved-holdout", reference="methods.md",
        )["request"]
        query.update(
            receipt=dataset["receipt"], predictions=save("validate", saved),
            baseline=save("fit", dict(artifact=model, model_sha256=digest(model), validation=before)),
        )
        reply = ml(query)
        assert "value" in reply, str(reply)[:500]
        result = reply["value"]
        assert not result["model_executed"] and not result["independent_validation"]
        assert result["total"] == 3 and result["reports"]["baseline"]["evaluation_operation"] == "fit"
        report = result["reports"]["predictions"]
        assert report["evaluation_operation"] == "validate"
        forces = np.concatenate([row["forces"] for row in labels[1:]])
        assert report["metrics"]["test"]["overall"]["force_component_rmse_ev_per_angstrom"] == pytest.approx(
            np.sqrt(np.mean(forces**2)) * .1
        )
        assert result["rmse_delta"]["force_component_rmse_ev_per_angstrom"] < 0
        assert len(result["export"]["content"].splitlines()) == 7
        extreme = report["largest_absolute_errors"]["max_force_vector_error_ev_per_angstrom"]
        original = saved["records"][extreme["prediction_location"]["file_frame_index"]]
        assert original["frame_id"] == extreme["frame_id"]
        assert extreme["frame_id"] in {i["frame_id"] for i in ml(report["geometry_request"])["value"]["items"]}
        assert ml(dict(query, dataset_split="validation"))["value"]["total"] == 1
        for change, code in (
            (dict(status="blocked", code="outside_support"), "saved_prediction_unavailable"),
            (dict(label_sha256="0" * 64), "mlp_dataset_label_pin_mismatch"),
            (dict(force_unit="Ha/bohr"), "invalid_saved_prediction"),
            (dict(stress_sign="pressure_positive"), "invalid_saved_prediction"),
            (dict(parent_id="changed"), "mlp_dataset_label_pin_mismatch"),
            (dict(split="validation"), "prediction_label_outside_split"),
        ):
            other = deepcopy(saved)
            other["records"][0].update(change)
            blocked = ml(dict(query, predictions=save("validate", other)))
            assert blocked["code"] == code and "value" not in blocked
        assert ml(query)["code"] == "mlp_source_digest_mismatch"
        missing = save("validate", dict(saved, records=saved["records"][1:]))
        assert ml(dict(query, predictions=missing))["code"] == "missing_prediction_labels"


def test_replaced_source_does_not_split_a_transitive_holdout_group(tmp_path: Path) -> None:
    import csv

    labels = _labels()
    # Frames 1/2 share their parent, frames 1/3 have distinct indices in a
    # single file. Re-exporting frame 3 alone must not create a second group.
    third = labels[3]
    third["source"].update(labels[1]["source"], source_frame_index=1)
    with _server(tmp_path) as ml:
        revision = ml(dict(operation="revise_dataset", frames=dict(inline=labels)))
        for step in (0, 1):
            base = dict(operation="inspect", receipt=revision["receipt"], dataset_split="test")
            page = ml(dict(base, section="dataset_prediction_extxyz"))["value"]
            score = _score(tmp_path / "shift.extxyz", page["extxyz"], .09, "MACE")
            for section in ("dataset_prediction_errors", "dataset_prediction_summary"):
                result = ml(dict(base, section=section, predictions=score, export_format="csv"))["value"]
                report = result["reports"]["predictions"]
                assert report["frames_with_source_history"] == step
                assert report["groups"] == 1 and report["scope_status"] == "single_group_descriptive_only"
                records = list(csv.DictReader(io.StringIO(result["export"]["content"])))
                assert len(records) == 3 and len({r["group"] for r in records}) == 1
                assert len({r["source_sha256"] for r in records}) == 2 + step
                assert all(r["split"] == "test" for r in records)
                if section == "dataset_prediction_errors":
                    assert all("source_history" not in item for item in result["items"])
            if step == 0:
                key = third["frame_id"]
                pin = next(item["label_sha256"] for item in page["items"] if item["frame_id"] == key)
                third["source"].update(source_ref="corrected", source_sha256=digest("new"), source_frame_index=0)
                revision = ml(dict(
                    operation="revise_dataset", previous=revision["receipt"], expected_labels={key: pin},
                    frames=dict(inline=[third]),
                ))
                assert "receipt" in revision, str(revision)[:280]
