"""Reject ambiguous training, scoring and feedback sources before opening files."""

import asyncio

import pytest
from chem_compute_ml.feature_explanation_model import CandidateExplanation
from mcp.client.stdio import stdio_client
from packages.chem_compute_core.tests._mcp_test_helpers import router_stdio_parameters

from mcp import ClientSession


def _invalid_requests(ref):
    frames = dict(imports=[ref])
    model = dict(receipt=ref, model_sha256="a" * 64)
    settings = dict(seed=9, epochs=4, learning_rate=0.006, force_weight=1, min_distance_angstrom=0.45)
    plan = dict(
        operation="plan_relabel",
        segments=[ref],
        budget=dict(max_candidates=1, budget=1, cost_per_label=1, cost_unit="calls"),
    )
    return [
        (dict(operation="fit", frames=frames, settings=settings,
              checkpoint_every_epochs=1, checkpoint_every_steps=1), "one optimizer checkpoint cadence"),
        (dict(operation="revise_dataset", frames={"dataset": ref}), "dataset and frame_ids"),
        (dict(operation="revise_dataset", frames=dict(frames, dataset=ref, frame_ids=["x"])),
         "select unique frame_ids"),
        (dict(operation="revise_dataset", remove=["x", "x"]), "duplicate dataset removals"),
        (dict(operation="validate", frames=frames, model=model, regression_tolerance={}),
         "requires previous_evaluation"),
        (dict(operation="score", model=model), "either geometries or trajectory_frame"),
        (dict(plan, segments=[]), "plan_relabel_requires_dynamics_or_neb_path"),
        (dict(plan, local={"force_disagreement_ev_per_angstrom": 0.1}),
         "local relabel windows require comparison_models"),
        (dict(plan, retry_feedback=ref), "retry_feedback requires previous_plans"),
        (dict(plan, reuse_scoring=ref), "reuse_scoring requires comparison_models"),
    ]


def test_ambiguous_inputs_do_not_launch_training_or_publish(tmp_path):
    async def run():
        missing = {"path": str(tmp_path / "missing.json"), "sha256": "b" * 64}
        output = tmp_path / "output"
        output.mkdir()
        params = router_stdio_parameters(tmp_path)
        async with stdio_client(params) as stream, ClientSession(*stream) as client:
            await client.initialize()
            for request, reason in _invalid_requests(missing):
                reply = await client.call_tool("chem_compute_call_tool", {
                    "server": "ml-train", "tool": "ml_train_mlp",
                    "arguments": {
                        "project_root": str(tmp_path), "output_dir": str(output), "request": request,
                    },
                })
                assert reply.structuredContent["handler_executed"], reply.structuredContent
                result = reply.structuredContent["result"]
                assert result["status"] == "blocked" and result["code"] == "invalid_input", result
                assert any(reason in issue["msg"] for issue in result["detail"]), result
                assert not list(output.iterdir())

    asyncio.run(run())


@pytest.mark.parametrize(("options", "reason"), [
    ({"candidates": None}, "requires_one_input_mode"),
    ({"datasets": [{}]}, "dataset_count_mismatch"),
    ({"pairs": [{"left": "a", "right": "a"}]}, "duplicate_or_self_pair"),
    ({"ratios": [{"numerator": "x", "denominator": "y", "minimum_abs_denominator": 0.01}]},
     "ratios_require_pairs"),
    ({"domain_policy": "supported_only",
      "ranking": {"removed_features": ["x"], "k": 1, "degeneracy": 0}},
     "ranking_requires_complete_diagnostic_pool"),
])
def test_candidate_explanation_requires_a_consistent_pool(options, reason):
    request = {"candidates": [{"sample_id": "a", "values": [1.2, 3.4]}], **options}
    with pytest.raises(ValueError, match=reason):
        CandidateExplanation.model_validate(request)
