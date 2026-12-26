"""Paired force diagnostics and explicit model choice on an independent panel."""

import asyncio
import math
from copy import deepcopy

import pytest
from chem_compute_ml.mlp_aimd import (
    AimdFrameBinding,
    _aimd_digest,
    feedback_report,
    import_aimd_labels,
)
from chem_compute_ml.mlp_fitting import (
    GenerationTolerance,
    _generation_review,
)
from chem_compute_ml.mlp_fitting_data import MlpError
from chem_compute_ml.mlp_neb import NebRequest
from mcp.client.stdio import stdio_client
from packages.chem_compute_core.tests._mcp_test_helpers import (
    router_stdio_parameters,
    skill_example,
)
from packages.chem_compute_ml.tests.test_mlp_dynamics import DoubleWell, _analytic_neb, _neb_request
from packages.chem_compute_ml.tests.test_mlp_workflow import (
    STATE,
    _dynamics,
    _import,
    _label,
    _manifest,
)

from mcp import ClientSession


@pytest.mark.parametrize("at_report", [True, False])
@pytest.mark.parametrize(("field", "value", "error"), [
    ("force_basis", "projected", "aimd_raw_forces_required"),
    ("force_units", "Ha/bohr", "aimd_label_units_mismatch"),
    ("force_unit", "kcal/mol/A", "aimd_label_units_mismatch"),
    ("energy_units", "Ry", "aimd_label_units_mismatch"),
    ("energy_unit", "eV/atom", "aimd_label_units_mismatch"),
    ("stress_sign", "pressure_positive", "aimd_native_stress_convention_mismatch"),
    ("stress_unit", "kbar", "aimd_native_stress_convention_mismatch"),
])
def test_standalone_feedback_does_not_override_label_conventions(field, value, error, at_report):
    manifest = _manifest([2.47])
    frame = manifest["frames"][0]
    frame.update(parent_id="group", trajectory_id="segment", electronic_state=STATE)
    binding = AimdFrameBinding(
        frame_id=frame["frame_id"], parent_id="group", trajectory_id="segment",
        split="train", electronic_state=STATE,
    )
    label = _label(frame, 0)
    label.update(stress_ev_per_angstrom3=[0.001, 0, 0, 0, 0, 0])

    def bind(fault):
        report = feedback_report(
            manifest, [label.copy()], method_ref=label["method_ref"], energy_kind=label["energy_kind"],
        )
        if fault:
            source = report if at_report else report["accepted"][0]["label"]
            source[field] = value
        return import_aimd_labels(
            report, [binding], energy_reference="fixture", expected_manifest=manifest,
        )

    with pytest.raises(MlpError, match=error):
        bind(True)
    assert bind(False)["frames"][0]["forces"] == label["forces_ev_per_angstrom"][::-1]


def test_import_seed_order_uses_trajectory_time_even_after_partial_feedback():
    manifest = _manifest([2.3, 2.4, 2.5])
    for frame in manifest["frames"]:
        frame["source"]["trajectory_id"] = "one-run"
        frame["frame_id"] = _aimd_digest({"geometry": frame["geometry"], "source": frame["source"]})
    frames = sorted(manifest["frames"], key=lambda item: item["frame_id"], reverse=True)
    bindings, labels = [], []
    for index, frame in enumerate(frames):
        frame.update(time_fs=0.5 * index, parent_id="group", trajectory_id="segment", electronic_state=STATE)
        bindings.append(AimdFrameBinding(
            frame_id=frame["frame_id"], parent_id="group", trajectory_id="segment",
            split="train", electronic_state=STATE,
        ))
        labels.append(_label(frame, index))

    def batch(indices, previous=None):
        report = feedback_report(
            manifest, [labels[i] for i in indices],
            method_ref=labels[0]["method_ref"], energy_kind=labels[0]["energy_kind"],
        )
        return import_aimd_labels(
            report, [bindings[i] for i in indices], energy_reference="fixture",
            expected_manifest=manifest, previous=previous,
        )

    full = batch([1, 0, 2])
    assert [row["frame_id"] for row in full["frames"]] == [row["frame_id"] for row in frames]
    assert batch([0], batch([2, 1])) == full
    early = batch([1])
    original = bindings[2]
    bindings[2] = original.model_copy(update={"rotation_group": "other"})
    with pytest.raises(MlpError, match="aimd_source_trajectory_group_mismatch"):
        batch([1, 2])
    with pytest.raises(MlpError, match="aimd_source_trajectory_group_mismatch"):
        batch([2], early)
    bindings[2] = original
    assert batch([0, 2], early) == full
    corrupted = deepcopy(early)
    corrupted["frames"][0]["frame_id"] = "foreign"
    with pytest.raises(MlpError, match="aimd_feedback_label_outside_plan"):
        batch([2], corrupted)
    frames[0]["time_fs"] = "unknown"
    with pytest.raises(MlpError, match="aimd_invalid_frame_time"):
        batch([0])


def test_pooled_regression_cannot_be_masked_by_lower_mean_per_frame_error():
    def panel(errors):
        return {
            "records": [
                {"frame_id": str(i), "label_sha256": str(i) * 64, "status": "ok",
                 "parent_id": "same", "trajectory_id": "same", "force_rmse_ev_per_angstrom": value}
                for i, value in enumerate(errors)
            ],
            "metrics": {"test": {"overall": {
                "frames": len(errors),
                "force_component_rmse_ev_per_angstrom": math.sqrt(sum(x * x for x in errors) / len(errors)),
            }}},
        }

    before = panel([1, 1]) | {"model_sha256": "a" * 64}
    after = panel([0, 1.8])
    tolerance = GenerationTolerance(force_ev_per_angstrom=0.1)
    summary = _generation_review(after, before, tolerance, "b" * 64)
    assert not summary["regressed_trajectories"]
    assert summary["diagnosis"] == "regression_detected"
    handoff = summary["force_handoff"]
    assert handoff["decision"] == "retain_previous" and handoff["model_sha256"] == before["model_sha256"]
    assert handoff["exceeded_splits"] == ["test"]
    assert handoff["by_split"]["test"]["delta_ev_per_angstrom"] == pytest.approx(1.8 / math.sqrt(2) - 1)
    with pytest.raises(MlpError, match="mlp_generation_evaluation_dataset_mismatch"):
        _generation_review(after, before | {"metrics": {}}, tolerance, "b" * 64)
    after["records"][1]["status"] = "blocked"
    del after["records"][1]["force_rmse_ev_per_angstrom"]
    incomplete = _generation_review(after, before, tolerance, "b" * 64)["force_handoff"]
    assert incomplete["decision"] == "insufficient_evidence"
    assert incomplete["model_sha256"] is None and incomplete["by_split"] == {}


def test_pinned_force_handoff_via_stdio(tmp_path):
    pytest.importorskip("sevenn")
    asyncio.run(_exercise(tmp_path.resolve()))


def test_neb_endpoint_diagnostics_exclude_frozen_reactions_and_keep_raw_path():
    class FrozenReaction(DoubleWell):
        def calculate(self, *args, **kwargs):
            super().calculate(*args, **kwargs)
            self.results["forces"][0] = [3, 4, 0]

    request = _neb_request(climb=True)
    band = _analytic_neb(request, 3, calculator=FrozenReaction())
    assert band["fixed_indices"] == [0]
    assert band["neb_fmax_target_ev_per_angstrom"] == request["fmax_ev_per_angstrom"]
    for endpoint, index in (("initial", 0), ("final", -1)):
        assert band["path"][index]["raw_fmax_ev_per_angstrom"] == pytest.approx(5)
        assert band["endpoint_active_fmax_ev_per_angstrom"][endpoint] == pytest.approx(0.3)
    malformed = _neb_request(fixed_indices=[1])
    malformed["final"]["positions_angstrom"].pop()
    with pytest.raises(ValueError, match="atom_count_mismatch"):
        NebRequest.model_validate(malformed)


async def _exercise(root):
    server = router_stdio_parameters(root)
    async with stdio_client(server) as stream, ClientSession(*stream) as client:
        await client.initialize()
        inventory = await client.call_tool("chem_compute_list_servers", {"compact": True})
        assert "ml-train" in inventory.structuredContent["servers"]
        tools = await client.call_tool("chem_compute_list_tools", {
            "server": "ml-train", "tools": ["ml_train_mlp", "mlp_read_receipt"], "detail": "full",
        })
        schemas = {t["name"]: t["inputSchema"] for t in tools.structuredContent["tools"]}
        assert "force_comparison" in schemas["ml_train_mlp"]["$defs"]["InferenceModelRef"]["properties"]

        async def call(request, failure=None):
            inspect = request["operation"] == "inspect"
            args = {"project_root": str(root), "artifact_read_root": str(root), "request": request}
            if not inspect:
                args["output_dir"] = str(root)
            response = await client.call_tool("chem_compute_call_tool", {
                "server": "ml-train", "tool": "mlp_read_receipt" if inspect else "ml_train_mlp",
                "arguments": args,
            })
            payload = response.structuredContent
            assert payload["handler_executed"], payload
            result = payload["result"]
            if failure:
                assert result["status"] == "blocked" and result["code"] == failure, result
            else:
                assert result["status"] == "ok", result
            return result

        async def labels(name, distances, splits, start):
            imported = await call(_import(
                root, _manifest(distances, name), splits, filename=f"{name}.json", base_index=start,
            ))
            return imported["receipt"]

        parent_data = await labels("base", [2.36, 2.45, 2.68], ["train", "train", "test"], 0)
        feedback = await labels("new", [2.5, 2.55, 2.59], ["train", "train", "test"], 10)
        panel = await labels("panel", [2.41, 2.48], ["test", "test"], 20)

        async def fit(inputs, **options):
            fitted = await call({
                "operation": "fit", "frames": {"imports": [inputs]},
                "settings": {"backend": "sevennet", "seed": 11, "epochs": 2, "learning_rate": 0.004,
                             "force_weight": 1, "min_distance_angstrom": 1.4},
                **options,
            })
            return {"receipt": fitted["receipt"], "model_sha256": fitted["model_sha256"]}

        parent = await fit(parent_data)
        validate = {"operation": "validate", "frames": {"imports": [panel]}}
        baseline = await call({**validate, "model": parent})
        child = await fit(feedback, initial=parent, independent_holdouts=[baseline["receipt"]])
        comparison = skill_example(
            "chem-ml-real-compute-runbook", "ml_train_mlp", case="generation_regression",
        )["request"]
        comparison.update(model=child, frames=validate["frames"], previous_evaluation=baseline["receipt"])
        comparison["regression_tolerance"] = {"force_ev_per_angstrom": 100}
        paired = await call(comparison)
        decision = paired["generation_comparison"]["force_handoff"]
        assert decision["decision"] == "candidate_for_review"
        assert decision["model_sha256"] == child["model_sha256"]
        assert paired["scientific_qualification"] == "not_assessed"
        assert paired["evaluation_sha256"] == baseline["evaluation_sha256"]
        assert decision["by_split"]["test"]["frames"] == 2
        assert (await call(comparison))["reused"]
        page = await call({
            "operation": "inspect", "receipt": paired["receipt"], "section": "generation_comparison",
            "offset": 1, "limit": 1,
        })
        assert page["value"]["force_handoff"] == decision
        assert len(page["value"]["frames"]["items"]) == 1
        pin = paired["receipt"]
        score = skill_example(
            "chem-ml-real-compute-runbook", "ml_train_mlp", case="force_handoff",
        )["request"]
        score["model"].update(child, force_comparison=pin)
        prediction = await call(score)
        assert prediction["model_sha256"] == decision["model_sha256"]
        assert (await call(score))["reused"]
        band = skill_example(
            "chem-ml-real-compute-runbook", "ml_train_mlp", case="neb_reaction_path",
            reference="methods.md",
        )["request"]
        initial = score["geometries"][0]
        final = deepcopy(initial)
        final["positions_angstrom"][1][0] += 0.1
        band.update(model=score["model"], steps=1)
        band["settings"].update(initial=initial, final=final, internal_images=1, candidate_count=1)
        fresh = await call(band)
        assert fresh["execution_requested"] and fresh["execution_performed"] and fresh["execution_completed"]
        assert fresh["source_mode"] == "real.local" and fresh["backend"] == "ml"
        assert fresh["applied_force_handoff"] == prediction["applied_force_handoff"] == {
            "receipt_sha256": pin["sha256"], "decision": "candidate_for_review",
            "model_sha256": child["model_sha256"], "evaluation_sha256": baseline["evaluation_sha256"],
        }
        assert fresh["endpoint_active_fmax_ev_per_angstrom"].keys() == {"initial", "final"}
        warm = await call(band)
        assert warm["execution_requested"] and warm["reused"] and not warm["execution_performed"]
        assert warm["applied_force_handoff"] == fresh["applied_force_handoff"]
        assert fresh["path_sha256"] == warm["path_sha256"]
        rejected = {**parent, "force_comparison": pin}
        await call({**band, "model": rejected}, "mlp_force_handoff_model_mismatch")
        await call({**score, "model": rejected}, "mlp_force_handoff_model_mismatch")
        await call(_dynamics(rejected), "mlp_force_handoff_model_mismatch")
        invalid = deepcopy(score)
        invalid["model"]["force_comparison"]["sha256"] = "0" * 64
        await call(invalid, "mlp_source_digest_mismatch")
        for tolerance in (None, {"energy_ev_per_atom": 100}, {"stress_ev_per_angstrom3": 1,
                                                             "force_ev_per_angstrom": 100}):
            other = await call({**comparison, "regression_tolerance": tolerance})
            assert other["generation_comparison"]["force_handoff"]["model_sha256"] is None
            guarded = {**child, "force_comparison": other["receipt"]}
            await call({**score, "model": guarded}, "mlp_force_handoff_incomplete")
        await call({**score, "model": {**child, "force_comparison": baseline["receipt"]}},
                   "mlp_force_handoff_incomplete")
        assert "applied_force_handoff" not in await call({**score, "model": child})
