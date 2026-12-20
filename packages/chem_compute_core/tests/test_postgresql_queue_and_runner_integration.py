"""In-memory baselines. The corresponding PostgreSQL cases live in test_real_postgresql_integration."""

from __future__ import annotations

from chem_compute_core.contracts import DomainRef, RunnerQueueState
from chem_compute_core.in_memory_queue_consumer import InMemoryQueueConsumer
from chem_compute_core.in_memory_runner_dispatcher import InMemoryRunnerDispatcher, MockEngineRunner
from chem_compute_core.queue_consumer import QueueTaskSpec, QueueTaskState
from chem_compute_core.runner_dispatcher import RunnerDispatchRequest
from chem_compute_core.test_authorization_helpers import setup_test_authorization


class TestInMemoryImplementationsBaseline:
    """Baseline tests using in-memory implementations.
    
    These tests verify the in-memory implementations work correctly and serve
    as a reference for the expected behavior of persistent implementations.
    """

    def test_in_memory_queue_consumer_basic_workflow(self) -> None:
        """Test basic queue consumer workflow with in-memory implementation."""
        # Set up test authorization ticket
        setup_test_authorization("auth.test.001")
        
        queue = InMemoryQueueConsumer()
        
        auth_ref = DomainRef(ref_type="authorization", ref_id="auth.test.001")
        decision_ref = DomainRef(ref_type="research_decision", ref_id="decision.test.001")
        
        # Enqueue task
        spec = QueueTaskSpec(
            task_id="test-task-001",
            campaign_id="campaign-001",
            graph_id="graph-001",
            node_id="node-001",
            engine_family="vasp",
            runner_profile_ref="local.mock",
            task_payload={"input": "test"},
            authorization_ref=auth_ref,
            decision_package_ref=decision_ref,
        )
        
        record = queue.enqueue_task(spec)
        assert record.spec.task_id == "test-task-001"
        assert record.state == QueueTaskState.READY
        
        # Get ready tasks
        ready_tasks = queue.get_ready_tasks(limit=10)
        assert len(ready_tasks) == 1
        assert ready_tasks[0].spec.task_id == "test-task-001"
        
        # Mark dispatched
        dispatched = queue.mark_dispatched(
            task_id="test-task-001",
            run_id="run-001",
            runner_profile_ref="local.mock",
        )
        assert dispatched.state == QueueTaskState.DISPATCHED
        
        # Update to running
        running = queue.update_runner_state(
            task_id="test-task-001",
            runner_state=RunnerQueueState.RUNNING,
        )
        assert running.state == QueueTaskState.RUNNING
        
        # Mark completed
        completed = queue.mark_completed(
            task_id="test-task-001",
            evidence_refs=("evidence-001",),
        )
        assert completed.state == QueueTaskState.COMPLETED
        assert completed.produced_evidence_refs == ("evidence-001",)
        
        # Get metrics
        metrics = queue.get_metrics()
        assert metrics.completed_count == 1

    def test_in_memory_runner_dispatcher_basic_workflow(self) -> None:
        """Test basic runner dispatcher workflow with in-memory implementation."""
        dispatcher = InMemoryRunnerDispatcher()
        
        # Register mock runner
        mock_runner = MockEngineRunner(
            engine_family="vasp",
            supported_profiles=("local.mock",),
            max_concurrent=10,
        )
        dispatcher.register_runner(engine_family="vasp", runner=mock_runner)
        
        # Get capabilities
        capabilities = dispatcher.get_capabilities(engine_family="vasp")
        assert len(capabilities) == 1
        assert capabilities[0].engine_family == "vasp"
        assert capabilities[0].available_capacity > 0
        
        # Dispatch task
        auth_ref = DomainRef(ref_type="authorization", ref_id="auth.test.001")
        decision_ref = DomainRef(ref_type="research_decision", ref_id="decision.test.001")
        
        request = RunnerDispatchRequest(
            task_id="test-task-001",
            campaign_id="campaign-001",
            engine_family="vasp",
            runner_profile_ref="local.mock",
            task_payload={"input": "test"},
            authorization_ref=auth_ref,
            decision_package_ref=decision_ref,
        )
        
        result = dispatcher.dispatch_task(request)
        
        # Should get receipt (not failure)
        assert hasattr(result, "run_id")
        assert result.task_id == "test-task-001"
        
        # Advance runner state
        mock_runner.advance_to_running(result.run_id)
        mock_runner.advance_to_completed(result.run_id)
        
        # Get status
        status = dispatcher.get_runner_status(run_id=result.run_id)
        assert status.state == RunnerQueueState.COMPLETED
        
        # Collect artifacts
        artifacts = dispatcher.collect_artifacts(run_id=result.run_id)
        assert len(artifacts) > 0


class TestQueueConsumerDependencyManagement:
    """Test dependency management across both implementations."""

    def test_dependency_resolution_in_memory(self) -> None:
        """Test that dependent tasks become ready when dependencies complete."""
        queue = InMemoryQueueConsumer()
        
        auth_ref = DomainRef(ref_type="authorization", ref_id="auth.test.002")
        decision_ref = DomainRef(ref_type="research_decision", ref_id="decision.test.002")
        
        # Enqueue task A (no dependencies)
        task_a = queue.enqueue_task(
            QueueTaskSpec(
                task_id="task-a",
                campaign_id="campaign-dep",
                graph_id="graph-dep",
                node_id="node-a",
                engine_family="vasp",
                runner_profile_ref="local.mock",
                task_payload={},
                authorization_ref=auth_ref,
                decision_package_ref=decision_ref,
            )
        )
        
        # Enqueue task B (depends on A)
        task_b = queue.enqueue_task(
            QueueTaskSpec(
                task_id="task-b",
                campaign_id="campaign-dep",
                graph_id="graph-dep",
                node_id="node-b",
                engine_family="gaussian",
                runner_profile_ref="local.mock",
                task_payload={},
                authorization_ref=auth_ref,
                decision_package_ref=decision_ref,
                depends_on_task_ids=("task-a",),
            )
        )
        
        # Initial state: A is READY, B is PENDING
        assert task_a.state == QueueTaskState.READY
        assert task_b.state == QueueTaskState.PENDING
        
        # Only A should be ready
        ready = queue.get_ready_tasks(limit=10)
        assert len(ready) == 1
        assert ready[0].spec.task_id == "task-a"
        
        # Complete task A
        queue.mark_dispatched(task_id="task-a", run_id="run-a", runner_profile_ref="local.mock")
        queue.update_runner_state(task_id="task-a", runner_state=RunnerQueueState.RUNNING)
        queue.mark_completed(task_id="task-a", evidence_refs=("evidence-a",))
        
        # Now B should be READY
        task_b_updated = queue.get_task("task-b")
        assert task_b_updated is not None
        assert task_b_updated.state == QueueTaskState.READY
        
        # B should appear in ready tasks
        ready_after = queue.get_ready_tasks(limit=10)
        assert len(ready_after) == 1
        assert ready_after[0].spec.task_id == "task-b"
