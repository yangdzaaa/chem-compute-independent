"""ORCA plugin contract; transport is supplied by the shared runner."""

from __future__ import annotations

from pathlib import Path

from chem_compute_core.contracts import (
    AnalysisResult,
    ArtifactBundle,
    CalculationTask,
    EngineFamily,
    FailureRecord,
    GateResult,
    GateStatus,
    MaterializedInputBundle,
    ParsedResult,
    ProbeResult,
    RecoveryPlan,
    RunnerArtifactCollectionRequest,
    RunnerArtifactCollectionResult,
    RunnerPollRequest,
    RunnerPort,
    RunnerQueueStatus,
    RunnerSubmitRequest,
    RunnerSubmitResult,
    RuntimeContext,
    Severity,
)
from chem_compute_core.local_engine_files import (
    local_reference_path,
    materialize_task_files,
    validate_task_files,
    verify_artifact_file,
)

from chem_compute_orca.inputs import audit_input
from chem_compute_orca.results import PARSER_CONTRACT, assess_output, parse_output


class OrcaEngine:
    engine_id = "orca.default"
    engine_family = EngineFamily.ORCA

    def probe(self, context: RuntimeContext) -> ProbeResult:
        return ProbeResult(
            plugin_id=self.engine_id,
            ok=True,
            message="ORCA input/output adapters available; executable availability is site-specific.",
            capabilities=[
                "render:explicit_local_inp",
                "parse:segment_bound_orca_output",
                "analyze:output_integrity_only",
                "submit:authorized_runner",
            ],
        )

    def validate_task(self, task: CalculationTask) -> GateResult:
        gate = validate_task_files(task, family=self.engine_family)
        if gate.status != GateStatus.PASS:
            return gate
        paths = [local_reference_path(ref) for ref in task.input_refs]
        inputs = [path for path in paths if path.suffix.lower() == ".inp"]
        blockers = []
        if len(inputs) != 1:
            blockers.append("one_orca_input_file_required")
        elif inputs[0].stat().st_size > 2_000_000:
            blockers.append("orca_input_size_limit")
        else:
            audit = audit_input(inputs[0].read_text(encoding="utf-8"))
            blockers.extend(audit["blockers"])
            blockers.extend(
                "orca_input_dependency_missing:" + name
                for name in audit["dependencies"]
                if name not in {path.name for path in paths}
            )
        return gate.model_copy(
            update={
                "status": GateStatus.BLOCKED if blockers else GateStatus.PASS,
                "blockers": blockers,
            }
        )

    def render_inputs(self, task: CalculationTask, workdir: Path) -> MaterializedInputBundle:
        return materialize_task_files(task, workdir, gate=self.validate_task(task))

    def submit(self, request: RunnerSubmitRequest, runner: RunnerPort) -> RunnerSubmitResult:
        return runner.submit(request)

    def observe(self, request: RunnerPollRequest, runner: RunnerPort) -> RunnerQueueStatus:
        return runner.poll(request)

    def collect(
        self, request: RunnerArtifactCollectionRequest, runner: RunnerPort
    ) -> RunnerArtifactCollectionResult:
        return runner.collect_artifacts(request)

    def parse(self, artifacts: ArtifactBundle) -> ParsedResult:
        outputs = [
            artifact
            for artifact in artifacts.artifacts
            if Path(artifact.uri).suffix.lower() == ".out"
        ]
        if len(outputs) != 1:
            raise ValueError("one_orca_output_artifact_required")
        artifact = outputs[0]
        data = parse_output(verify_artifact_file(artifact))
        if data["source_sha256"] != artifact.sha256.lower():
            raise ValueError("artifact_changed_before_parsing")
        return ParsedResult(
            task_id=artifact.producer_ref or artifacts.run_id,
            parser_id=PARSER_CONTRACT,
            data=data,
            artifact_refs=[artifact.artifact_id],
        )

    def analyze(self, parsed: ParsedResult) -> AnalysisResult:
        assessment = assess_output(parsed.data, {})
        return AnalysisResult(
            task_id=parsed.task_id,
            analyzer_id="orca.output-integrity.v1",
            summary=assessment,
            gate_results=[
                GateResult(
                    gate_id="orca.output-integrity.v1",
                    status=GateStatus.PASS
                    if assessment["status"] == "pass"
                    else GateStatus.BLOCKED,
                    severity=Severity.INFO if assessment["status"] == "pass" else Severity.HIGH,
                    message="Output integrity; expected method and species remain separate.",
                    blockers=assessment["blockers"],
                )
            ],
        )

    def recover(self, failure: FailureRecord) -> RecoveryPlan:
        return RecoveryPlan(
            recoverable=False,
            strategy="inspect_original_orca_output",
            actions=["Inspect original output and revise the existing project input explicitly."],
        )
