"""Replay a two-node DAG through the in-memory queue and simulated runners.

Run from the workspace root with python examples/campaign_queue_replay_demo.py.
"""

from __future__ import annotations

import sys
from pathlib import Path

_workspace_root = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(path) for path in sorted((_workspace_root / "packages").glob("*/src"))]

from chem_compute_campaign.task_graph import CampaignDagScheduleStatus

from chem_compute_campaign import CampaignDagNodeSpec, CampaignQueueOrchestrator
from chem_compute_core import (
    DomainRef,
    InMemoryQueueConsumer,
    InMemoryRunnerDispatcher,
    MockEngineRunner,
    QueueTaskState,
    RunnerDispatchReceipt,
)


class DemoRunner(MockEngineRunner):
    """Expose the mock artifact using its declared DAG output reference."""

    def __init__(self, node: CampaignDagNodeSpec) -> None:
        super().__init__(node.engine_family, ("default.runner",))
        self.outputs = node.evidence_output_refs

    def collect_artifacts(self, run_id: str) -> tuple[str, ...]:
        return self.outputs if super().collect_artifacts(run_id) else ()


def create_simple_campaign_dag() -> tuple[CampaignDagNodeSpec, ...]:
    """Create a simple two-node campaign DAG for demonstration.

    Returns:
        Tuple of two campaign nodes: VASP relax followed by Gaussian opt
    """
    # Node 1: VASP relaxation (no dependencies)
    vasp_node = CampaignDagNodeSpec(
        node_id="vasp-relax-001",
        engine_family="vasp",
        owner_package="chem_compute_vasp",
        node_type="engine_task_plan",
        task_ref_id="task.vasp.relax.001",
        task_ref_type="vasp_relax",
        depends_on=(),
        resource_hints={"cpu_cores": 4, "memory_gb": 8},
        evidence_output_refs=("evidence.vasp.relax.001",),
        qualification_ceiling="engineering_validation_only",
    )

    # Node 2: Gaussian optimization (depends on VASP)
    gaussian_node = CampaignDagNodeSpec(
        node_id="gaussian-opt-001",
        engine_family="gaussian",
        owner_package="chem_compute_gaussian",
        node_type="engine_task_plan",
        task_ref_id="task.gaussian.opt.001",
        task_ref_type="gaussian_opt",
        depends_on=("vasp-relax-001",),
        resource_hints={"cpu_cores": 2, "memory_gb": 4},
        evidence_output_refs=("evidence.gaussian.opt.001",),
        qualification_ceiling="engineering_validation_only",
    )

    return (vasp_node, gaussian_node)


def main() -> int:
    print("In-memory simulation only. No engine jobs will be submitted.")
    nodes = create_simple_campaign_dag()
    queue = InMemoryQueueConsumer()
    dispatcher = InMemoryRunnerDispatcher()
    runners = {node.engine_family: DemoRunner(node) for node in nodes}
    for engine, runner in runners.items():
        dispatcher.register_runner(engine, runner)

    orchestrator = CampaignQueueOrchestrator(queue_consumer=queue, runner_dispatcher=dispatcher)
    binding = orchestrator.submit_campaign(
        campaign_id="demo-campaign-001",
        graph_id="demo-graph-001",
        nodes=nodes,
        authorization_ref=DomainRef(ref_type="authorization", ref_id="auth.demo.campaign.001"),
        decision_package_ref=DomainRef(ref_type="research_decision", ref_id="decision.demo.campaign.001"),
    )
    for node in nodes:
        # This example is a chain. Only one task can be ready at each step.
        receipts = orchestrator.dispatch_ready_tasks(campaign_id=binding.campaign_id)
        if len(receipts) != 1 or not isinstance(receipts[0], RunnerDispatchReceipt):
            raise RuntimeError(f"Expected one dispatch for {node.node_id}, received {receipts}")
        receipt = receipts[0]
        if receipt.task_id != f"{binding.campaign_id}.{node.node_id}":
            raise RuntimeError(f"Unexpected dispatch order: {receipt.task_id}")
        print(f"Dispatched {node.node_id} through {receipt.engine_family}")
        runner = runners[receipt.engine_family]
        for advance in (runner.advance_to_running, runner.advance_to_completed):
            advance(receipt.run_id)
            schedule = orchestrator.poll_and_update(
                campaign_id=binding.campaign_id, graph_id=binding.graph_id, nodes=nodes
            )
        task = queue.get_task(receipt.task_id)
        if not task or task.state != QueueTaskState.COMPLETED or not task.completion_receipt:
            raise RuntimeError(f"Missing completion receipt for {node.node_id}")
        print(f"Completed {node.node_id} with {task.produced_evidence_refs}")

    if schedule.status != CampaignDagScheduleStatus.COMPLETED:
        raise RuntimeError(f"Campaign unfinished: {schedule.status}")
    print("Both simulated tasks completed with their declared evidence references.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
