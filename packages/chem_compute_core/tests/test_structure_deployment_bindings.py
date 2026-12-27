"""Isolated deployment observations must describe files inside the bound root."""

import pytest
from pydantic import ValidationError
from test_structure_review_recovery import _materialize
from test_structure_review_runtime_deployment import _materialization_inputs
from tools.mcp import structure_review_runtime_deployment as deployment
from tools.mcp.structure_review_runtime_installation_state import inspect_independent_installation


@pytest.mark.parametrize(
    "alias",
    [".", "pkg/./x.py", "pkg//x.py", "pkg/", "D:/file.py", "pkg/a\\b", "../file", "pkg/potcar"],
)
def test_deployment_file_identity_has_one_relative_spelling(alias):
    with pytest.raises(ValidationError):
        deployment.DeploymentFileDigest(relative_path=alias, byte_size=0, sha256="0" * 64)


@pytest.mark.parametrize("before", [True, False])
def test_redirecting_manifest_to_identical_bytes_must_prevent_install(tmp_path, before):
    inputs = _materialization_inputs(tmp_path)
    manifest = inputs[0].install_manifest_path
    other = tmp_path / "unrelated.json"
    original = manifest.read_bytes()

    def redirect(_path):
        manifest.rename(other)
        manifest.symlink_to(other)

    if before:
        redirect(None)
    with pytest.raises(deployment.StructureReviewDeploymentError, match="manifest"):
        if before:
            _materialize(inputs)
        else:
            _materialize(inputs, acl=redirect)
    assert other.read_bytes() == original
    assert not (manifest.parent / "identity").exists()
    assert not (manifest.parent / "config").exists()
    manifest.unlink()
    other.rename(manifest)
    assert _materialize(inputs).runtime_config_path.is_file()


@pytest.mark.parametrize("name", ["packages", "tools"])
def test_rebinding_does_not_accept_redirected_payload_directories(tmp_path, name):
    result = _materialize(_materialization_inputs(tmp_path))
    root = result.installation_root
    for folder in ["packages", "tools"]:
        (root / folder).mkdir(exist_ok=True)
    assert inspect_independent_installation(root)
    alternate = tmp_path / f"other-{name}"
    (root / name).rename(alternate)
    (root / name).symlink_to(alternate, target_is_directory=True)
    assert inspect_independent_installation(root) is None
