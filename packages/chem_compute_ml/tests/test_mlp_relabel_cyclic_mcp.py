"""Cyclic axis changes must not consume a new DFT slot for known geometry."""

from collections.abc import Callable
from copy import deepcopy
from hashlib import sha256
from pathlib import Path

from chem_compute_core.runtime_support import JsonDict
from chem_compute_ml.mlp_workflow import _receipt_bytes
from packages.chem_compute_ml.tests.test_mlp_dynamics import analytic_segment, settings
from packages.chem_compute_ml.tests.test_mlp_indexed_extxyz import _server
from packages.chem_compute_ml.tests.test_mlp_workflow import _dataset_frame


def _segment(path: Path, shift: int, charge: int = 0) -> tuple[JsonDict, JsonDict]:
    setup: Callable[..., JsonDict] = settings
    run: Callable[..., JsonDict] = analytic_segment
    encode: Callable[..., bytes] = _receipt_bytes
    request = setup(
        electronic_state=dict(charge=charge, multiplicity=1),
        candidate_stride=1, trajectory_id=path.stem, parent_id=path.stem,
    )
    cell = request["geometry"]["cell_angstrom"]
    request["geometry"]["cell_angstrom"] = cell[shift:] + cell[:shift]
    result = run(request, 2)
    raw = encode(result, operation="dynamics")
    path.write_bytes(raw)
    return dict(path=str(path), sha256=sha256(raw).hexdigest()), result


def test_cyclic_relabel_history_and_holdout(tmp_path: Path) -> None:
    first, segment = _segment(tmp_path / "pair.json", 0)
    second, _ = _segment(tmp_path / "cycled.json", 1)
    charged, _ = _segment(tmp_path / "charged.json", 2, 2)
    make: Callable[[int], JsonDict] = _dataset_frame
    held = make(9)
    held.update(split="test", geometry=deepcopy(segment["relabel_candidates"][0]["geometry"]))
    budget = dict(max_candidates=8, budget=8, cost_per_label=1, cost_unit="fixture")
    plan = dict(operation="plan_relabel", budget=budget)
    with _server(tmp_path) as ml:
        original = ml(dict(plan, segments=[first]))
        assert original["manifest"]["frames_count"] == 2
        dataset = ml(dict(operation="revise_dataset", frames=dict(inline=[make(0), held])))
        assert "receipt" in dataset, dataset

        def manifest(**updates: object) -> JsonDict:
            response = ml(dict(plan, **updates))
            assert "receipt" in response, response
            return dict(ml(dict(operation="inspect", receipt=response["receipt"], section="manifest"))["value"])

        protected = manifest(segments=[second], known_datasets=[dataset["receipt"]])
        assert protected["excluded_protected_holdout"] == 1
        assert [frame["step"] for frame in protected["frames"]] == [2]
        assert protected["planned_cost"] == 1
        repeat = manifest(segments=[second], previous_plans=[original["receipt"]])
        assert repeat["planned_cost"] == 0 and repeat["excluded_duplicate_or_previously_planned"] == 2
        combined = manifest(segments=[first, second, charged])
        assert len(combined["frames"]) == 4 and combined["excluded_duplicate_or_previously_planned"] == 2
        assert sorted(frame["electronic_state"]["charge"] for frame in combined["frames"]) == [0, 0, 2, 2]


def test_mixed_single_points_and_outstanding_retry(tmp_path: Path) -> None:
    from packages.chem_compute_ml.tests.test_mlp_workflow import _label, _source

    segment, _ = _segment(tmp_path / "pair.json", 0)
    budget = dict(max_candidates=2, budget=2, cost_per_label=1, cost_unit="fixture")
    plan = dict(operation="plan_relabel", segments=[segment], budget=budget)
    with _server(tmp_path) as ml:
        first = ml(plan)["receipt"]
        a, b = ml(dict(operation="inspect", receipt=first, section="manifest_frames"))["value"]["items"]
        labels = [_label(a, 0), _label(b, 1)]
        for label in labels:
            # _label wraps the reversed pair by 9 Å; this segment's cell is 8 Å.
            label["positions_angstrom"][0][0] -= 1
        labels[1]["scf_status"] = "failed"
        files = [_source(tmp_path / f"label{i}.json", label) for i, label in enumerate(labels)]
        bindings = [dict(split="train", **{k: row[k] for k in (
            "frame_id", "trajectory_id", "parent_id", "electronic_state",
        )}) for row in (a, b)]
        feedback = dict(method_ref=labels[0]["method_ref"], energy_kind=labels[0]["energy_kind"], labels=files)
        request = dict(operation="import_aimd", feedback_plan=first, energy_reference="fixture",
                       bindings=bindings, single_point_feedback=feedback)
        pending = ml(request)
        assert pending["status"] == "partial" and pending["frames_count"] == 1
        assert pending["rejected"][0]["frame_id"] == b["frame_id"]
        valid, = ml(dict(operation="inspect", receipt=pending["receipt"], section="frames"))["value"]["items"]
        assert valid["frame_id"] == a["frame_id"] and valid["forces"] == labels[0]["forces_ev_per_angstrom"][::-1]
        retry = dict(plan, previous_plans=[first], retry_feedback=pending["receipt"], budget=dict(budget, budget=1))
        second = ml(retry)
        assert second["manifest"]["planned_cost"] == 1
        assert second["manifest"]["retry_feedback_counts"]["selected_from_rejected"] == 1
        queued = second["receipt"]
        assert ml(request)["receipt"] == pending["receipt"]
        assert ml(retry)["reused"]
        assert ml(dict(retry, previous_plans=[queued, first]))["manifest"]["planned_cost"] == 0
        # A failure of the retry itself releases its own reservation, not a sibling's.
        failed = ml(dict(request, feedback_plan=queued, bindings=bindings[1:],
                         single_point_feedback=dict(feedback, labels=files[1:])))
        def resume(receipt: JsonDict) -> JsonDict:
            return ml(dict(operation="inspect", receipt=receipt, section="relabel_resume"))

        reopened = resume(failed["receipt"])["value"]
        inputs = reopened["plan_inputs"]
        assert inputs["previous_plans"] == [first, queued]
        assert inputs["known_labels"] == [pending["receipt"], failed["receipt"]]
        assert inputs["segments"] == [segment] and "budget" not in inputs and "retry_feedback" not in inputs
        assert ml(dict(inputs, budget=budget))["manifest"]["planned_cost"] == 0
        assert reopened["retry_feedback_for_review"] == failed["receipt"]
        again = ml(dict(inputs, budget=budget, retry_feedback=reopened["retry_feedback_for_review"]))
        assert again["manifest"]["retry_feedback_counts"]["selected_from_rejected"] == 1
        fixed = _source(tmp_path / "fixed.json", dict(labels[1], scf_status="converged", artifact_sha256="c"*64))
        done = ml(dict(request, previous_import=pending["receipt"], bindings=bindings[1:],
                       single_point_feedback=dict(feedback, labels=[fixed])))
        assert done["status"] == "ok" and done["frames_count"] == 2
        assert ml(dict(retry, retry_feedback=done["receipt"]))["manifest"]["planned_cost"] == 0
        resumed = resume(again["receipt"])["value"]["plan_inputs"]
        assert resumed["previous_plans"] == [first, queued, again["receipt"]]
        assert ml(dict(resumed, budget=budget))["manifest"]["planned_cost"] == 0
        for role, pin in (("segments", segment), ("known_labels", pending["receipt"]), ("previous_plans", queued)):
            path = Path(pin["path"])
            saved = path.read_bytes()
            path.unlink()
            missing = resume(again["receipt"])
            assert missing["code"] == "mlp_source_file_required"
            assert missing["detail"] == dict(role=role, expected=pin)
            path.write_bytes(saved)
        assert resume(again["receipt"])["value"]["plan_inputs"] == resumed
        Path(queued["path"]).write_bytes(b"replaced")
        assert resume(again["receipt"])["code"] == "mlp_source_digest_mismatch"
