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
