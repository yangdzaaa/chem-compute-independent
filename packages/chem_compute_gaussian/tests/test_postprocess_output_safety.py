"""Exercise only the generated shell guard with inert stand-ins for the utilities."""

import shutil
import subprocess

import pytest
from chem_compute_core.submission_gate import (
    SubmissionHashBinding,
    SubmissionInputManifest,
    TrustedSubmissionReadback,
)
from chem_compute_gaussian.postprocess import (
    GaussianPostprocessRunnerPackageRequest,
    build_gaussian_postprocess_node,
    build_gaussian_postprocess_runner_package,
)
from packages.chem_compute_gaussian.tests.test_postprocess import (
    _authorization,
    _binding,
    _binding_for_readback,
    _node_request,
    _staged_bundle,
    _staged_readback,
)


def test_plan_cannot_replace_source_by_changing_case():
    request = _node_request("cube_generate")
    plan = build_gaussian_postprocess_node(request.model_copy(update={
        "output_relative_path": request.input_artifact.relative_path.upper(),
    }))
    assert "gaussian_postprocess_output_overwrites_input" in plan.blockers
    assert not plan.ready_for_materialization


@pytest.mark.parametrize(("mutation", "reason"), [
    ("output", "gaussian_postprocess_staged_output_conflict"),
    ("duplicate", "gaussian_postprocess_duplicate_staged_path"),
    ("role", "gaussian_postprocess_staged_input_role_mismatch"),
    ("missing_source", "gaussian_postprocess_staged_input_missing"),
    ("missing_script", "gaussian_postprocess_staged_script_missing"),
    ("old_receipt", "gaussian_postprocess_staged_script_digest_mismatch"),
    ("old_binding", "gaussian_postprocess_remote_binding_readback_mismatch"),
    ("target", "gaussian_postprocess_remote_binding_target_mismatch"),
])
def test_staged_cube_input_cannot_reuse_an_incompatible_plan(mutation, reason):
    req = _node_request("cube_generate")
    plan = build_gaussian_postprocess_node(req)
    previous = build_gaussian_postprocess_node(req.model_copy(update={"grid": "-2"}))
    bundle = _staged_bundle(plan)
    source, script = bundle.file_manifest
    authorization = _authorization()
    if mutation == "output":
        bundle.file_manifest.append(source.model_copy(update={"relative_path": plan.output_relative_path.upper()}))
    elif mutation == "duplicate":
        bundle.file_manifest.append(source.model_copy(update={"relative_path": source.relative_path.upper()}))
    elif mutation == "role":
        source.role = "checkpoint"
    elif mutation == "missing_source":
        bundle.file_manifest = [script]
    elif mutation == "missing_script":
        bundle.file_manifest = [source]
    elif mutation == "target":
        authorization = authorization.model_copy(update={"target_environment": "cluster:other"})
    package = build_gaussian_postprocess_runner_package(GaussianPostprocessRunnerPackageRequest(
        plan=plan, materialized_input_bundle=bundle, authorization=authorization,
        staged_readback=_staged_readback(previous if mutation == "old_receipt" else plan),
        remote_execution_binding=_binding(previous if mutation == "old_binding" else plan),
    ))
    assert reason in package.blockers and not package.ready_for_runner
    assert package.runner_submit_request is None and package.execution_package is None


@pytest.mark.parametrize(("alternate", "reason"), [
    ("source", "gaussian_postprocess_duplicate_staged_path"),
    ("target", "gaussian_postprocess_staged_output_conflict"),
])
def test_readback_cannot_add_a_case_alias_to_an_otherwise_clean_bundle(alternate, reason):
    plan = build_gaussian_postprocess_node(_node_request("cube_generate"))
    trusted = _staged_readback(plan)
    alias = plan.input_artifact.relative_path if alternate == "source" else plan.output_relative_path
    manifest = SubmissionInputManifest.issue(
        namespace=trusted.manifest.namespace,
        files=(*trusted.manifest.files, SubmissionHashBinding(label=alias.upper(), sha256="e" * 64)),
        structure_sha256=trusted.manifest.structure_sha256, script_sha256=trusted.manifest.script_sha256,
    )
    readback = TrustedSubmissionReadback.issue(
        **trusted.model_dump(mode="python", exclude={"receipt_id", "content_sha256", "manifest"}),
        manifest=manifest,
    )
    package = build_gaussian_postprocess_runner_package(GaussianPostprocessRunnerPackageRequest(
        plan=plan, materialized_input_bundle=_staged_bundle(plan),
        authorization=_authorization(), staged_readback=readback,
        remote_execution_binding=_binding_for_readback(readback),
    ))
    assert reason in package.blockers and not package.ready_for_runner
    assert package.runner_submit_request is None


@pytest.mark.parametrize(("field", "value", "reason"), [
    ("allowed_plugins", ["ops.ssh_slurm"], "plugin_not_allowed"),
    ("allowed_plugins", ["gaussian.default"], "runner_plugin_not_allowed"),
    ("allowed_commands", ["cubegen"], "submit_command_not_allowed"),
    ("allowed_actions", ["run.submit"], "action_not_allowed"),
    ("max_storage_gb", 0.001, "storage_budget_exceeded"),
    ("stop_conditions", ["stop_on_nonzero_exit"], "stop_condition_mismatch"),
])
def test_cube_plan_does_not_inherit_ungranted_operations(field, value, reason):
    plan = build_gaussian_postprocess_node(_node_request("cube_generate"))
    authorization = _authorization().model_copy(update={field: value})
    package = build_gaussian_postprocess_runner_package(GaussianPostprocessRunnerPackageRequest(
        plan=plan, materialized_input_bundle=_staged_bundle(plan),
        authorization=authorization, staged_readback=_staged_readback(plan),
        remote_execution_binding=_binding(plan),
    ))
    assert "gaussian_postprocess_authorization_" + reason in package.blockers
    assert not package.ready_for_runner and package.runner_submit_request is None


@pytest.mark.skipif(shutil.which("bash") is None, reason="generated job scripts require bash")
@pytest.mark.parametrize("operation", ["checkpoint_validate", "formatted_checkpoint", "geometry_extract", "cube_generate"])
def test_generated_script_rejects_stale_output_and_empty_input(tmp_path, operation):
    plan = build_gaussian_postprocess_node(_node_request(operation))
    source = tmp_path / plan.input_artifact.relative_path
    target = tmp_path / plan.output_relative_path
    marker = tmp_path / "called"
    # Input guard must run before either a redirect or a utility with an output path.
    script = "module() { :; }\n" + plan.utility + "() { touch called; echo mock; }\n" + plan.script_text

    def run():
        return subprocess.run(["bash", "-c", script], cwd=tmp_path, check=False).returncode

    source.write_bytes(b"checkpoint")
    target.write_bytes(b"prior result")
    assert run() != 0 and not marker.exists() and target.read_bytes() == b"prior result"
    target.unlink()
    target.symlink_to("absent")
    assert run() != 0 and not marker.exists() and not (tmp_path / "absent").exists()
    target.unlink()
    source.write_bytes(b"")
    assert run() != 0 and not marker.exists()
    source.write_bytes(b"checkpoint")
    result = run()
    assert marker.exists()
    if plan.command_manifest.stdout_relative_path:
        assert result == 0 and target.read_bytes() == b"mock\n"
    else:
        assert result != 0 and not target.exists()
