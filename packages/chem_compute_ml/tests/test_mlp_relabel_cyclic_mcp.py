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
