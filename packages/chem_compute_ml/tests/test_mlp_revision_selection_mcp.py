"""Hash-order pages are not durable identities across dataset revisions."""

from collections.abc import Callable
from io import StringIO
from pathlib import Path

from ase.io import read
from chem_compute_core.runtime_support import JsonDict
from packages.chem_compute_core.tests._mcp_test_helpers import skill_example
from packages.chem_compute_ml.tests.test_mlp_indexed_extxyz import _server
from packages.chem_compute_ml.tests.test_mlp_workflow import _dataset_frame


def test_incremental_selection_replays_by_identity_not_page_position(tmp_path: Path) -> None:
    frame: Callable[[int], JsonDict] = _dataset_frame
    old, edit, remove, held, *new = [frame(i) for i in range(22)]
    held["split"] = "test"
    with _server(tmp_path) as ml:
        base = ml(dict(operation="revise_dataset", frames=dict(inline=[old, edit, remove, held])))["receipt"]
        index = dict(operation="inspect", receipt=base, section="dataset_labels", dataset_split="train")
        labels = ml(index)["value"]
        pins = {row["frame_id"]: row["label_sha256"] for row in labels["items"]}
        assert len(pins) == 3 and labels["items"][0]["source_frame_index"] == 0
        assert ml(labels["selection"]["export_request"])["value"]["total"] == 3
        pins.pop(old["frame_id"])
        delta = dict(operation="revise_dataset", previous=base, expected_labels=pins,
                     frames=dict(inline=[old, dict(edit, energy=.5), *new]), remove=[remove["frame_id"]])
        after = ml(delta)
        assert after["duplicate_labels"] == 1 and after["checked_labels"] == len(new) + 1
        assert ml(delta)["reused"]
        receipt = after["receipt"]
        diff = skill_example("chem-ml-real-compute-runbook", "mlp_read_receipt", case="dataset_diff")["request"]
        diff.update(receipt=receipt, compare_dataset=base)
        page = ml(diff)["value"]
        assert page["direct_update"]
        choices = page["page_selections"]
        assert set(choices) == {"added", "changed"}
        assert ml(choices["changed"]["export_request"])["value"]["items"][0]["frame"]["energy"] == .5
        additions = choices["added"]["frames"]
        assert set(additions["frame_ids"]) == {row["frame_id"] for row in new}
        replay = ml(dict(operation="revise_dataset", previous=receipt, frames=additions))
        assert replay["checked_labels"] == 0 and replay["duplicate_labels"] == len(new)
        assert replay["dataset_sha256"] == after["dataset_sha256"]
        export = choices["added"]["export_request"]
        first = ml(export)["value"]
        last = ml(dict(export, offset=first["next_offset"]))["value"]
        assert first["next_offset"] == 16 and len(last["items"]) == 2
        assert [r["frame_id"] for r in first["items"] + last["items"]] == additions["frame_ids"]
        ids = [additions["frame_ids"][-1], additions["frame_ids"][0]]
        mace = ml(dict(export, section="dataset_mace_extxyz", frame_ids=ids))["value"]
        assert [r["frame_id"] for r in mace["items"]] == ids
        images = read(StringIO(mace["extxyz"]), format="extxyz", index=":")
        assert [image.info["label_digest"] for image in images] == [
            "sha256:" + r["label_sha256"] for r in (last["items"][-1], first["items"][0])
        ]
        for extra, reason in ((remove, "missing"), (held, "wrong_split")):
            blocked = ml(dict(export, frame_ids=additions["frame_ids"] + [extra["frame_id"]]))
            assert blocked["code"] == "mlp_dataset_frame_" + reason
        assert ml(dict(export, receipt=base))["code"] == "mlp_dataset_frame_missing"
        assert ml(dict(diff, dataset_split="test"))["value"]["total"] == 0
        conflict = dict(frame(25), parent_id=held["parent_id"])
        blocked = ml(dict(operation="revise_dataset", previous=replay["receipt"], frames=dict(inline=[conflict])))
        assert "cross_split_parent" in blocked["code"]
        # A different branch can reclassify the same ID; it is not a safe update.
        separate = ml(dict(operation="revise_dataset", frames=dict(inline=[dict(held, split="train")])))
        change = ml(dict(diff, receipt=separate["receipt"]))["value"]
        assert not change["direct_update"] and not change["page_selections"]


def test_pre_fit_quality_reads_active_shards_and_keeps_holdout_labels_blind(tmp_path: Path) -> None:
    import pytest
    from ase import units

    frame: Callable[[int], JsonDict] = _dataset_frame
    old, mapped, calm, held, valid = [frame(i) for i in range(5)]
    old.update(forces=[[300, 0, 0], [-300, 0, 0]], structure_class="withdrawn")
    mapped.update(label_to_geometry=[1, 0], force_species=["Cl", "Na"], force_unit="Ha/bohr",
                  forces=[[.03, .04, 0], [0, 0, 0]], structure_class="surface")
    calm.update(parent_id=mapped["parent_id"], forces=[[0, 0, 0], [0, 0, 0]])
    held.update(split="test", forces=[[0, 0, 700], [0, 0, -700]], structure_class="edge")
    held["geometry"]["species"] = ["K", "Cl"]
    valid.update(split="validation", structure_class="surface")
    with _server(tmp_path) as ml:
        before = ml(dict(operation="revise_dataset", frames=dict(inline=[old, mapped, calm, held, valid])))
        labels = ml(dict(operation="inspect", receipt=before["receipt"], section="dataset_labels"))["value"]
        pins = {r["frame_id"]: r["label_sha256"] for r in labels["items"] if r["frame_id"] == old["frame_id"]}
        after = ml(dict(operation="revise_dataset", previous=before["receipt"], expected_labels=pins, remove=list(pins)))
        query = skill_example("chem-ml-real-compute-runbook", "mlp_read_receipt", case="dataset_quality")["request"]
        query.update(receipt=after["receipt"])
        report = ml(query)["value"]
        assert report["dataset_sha256"] == after["dataset_sha256"] and not report["model_executed"]
        splits = report["splits"]
        assert splits["train"]["frames"] == 2 and splits["train"]["parents"] == 1
        assert splits["train"]["unclassified_frames"] == 1
        assert splits["train"]["elements"]["Cl"] == dict(atoms=2, frames=2, parents=1)
        assert splits["validation"]["classes_absent_from_train"] == 0
        assert splits["test"]["elements_absent_from_train"] == ["K"]
        assert splits["test"]["structure_classes"] == [dict(name="edge", frames=1, absent_from_train=True)]
        peak, zero = report["training_force_peaks"]
        assert peak["norm_ev_per_angstrom"] == pytest.approx(.05 * units.Hartree / units.Bohr)
        assert peak["geometry_atom_index"] == 1 and peak["element"] == "Cl"
        assert zero["norm_ev_per_angstrom"] == 0
        assert ml(dict(query, limit=1))["value"]["training_force_peaks"] == [peak]
        items = ml(report["peak_export_request"])["value"]["items"]
        assert [r["frame_id"] for r in items] == [mapped["frame_id"], calm["frame_id"]]
        assert items[0]["label_sha256"] == peak["label_sha256"] and items[0]["frame"]["force_unit"] == "Ha/bohr"
