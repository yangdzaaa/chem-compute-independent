"""Replay selected existing scientific fixtures through the installed launch command."""

import importlib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
SOURCE_ENTRY = ROOT / "tools/mcp/chem_mcp_server.py"


@pytest.fixture(scope="module")
def portable(tmp_path_factory):
    from tools.mcp.install_portable_mcp import install

    return install(tmp_path_factory.mktemp("portable-science").resolve() / "科研 副本")


@pytest.mark.parametrize(
    ("module_name", "test_name", "kwargs"),
    [
        ("md.tests.test_interface_stdio", "test_router", {}),
        (
            "md.tests.test_aimd_mcp",
            "test_aimd_native_sidecar_watermark_resumes_once_across_processes",
            {"engine": "vasp"},
        ),
        ("md.tests.test_aimd_mcp", "test_aimd_tool_selection_to_mlp_and_project_scope", {}),
        ("ml.tests.test_mlp_workflow", "test_source_stdio_mlp_full_workflow", {}),
    ],
    ids=["md-interface", "aimd-native-replay", "aimd-mlp-bridge", "mlp-scoring-shards"],
)
def test_installed_scientific_workflows(portable, tmp_path, monkeypatch, module_name, test_name, kwargs):
    import mcp

    # Keep the existing fixtures and scientific assertions, changing only the SDK process entry.
    module = importlib.import_module("packages.chem_compute_" + module_name)
    original = mcp.StdioServerParameters
    launches = []

    def installed_parameters(*args, **fields):
        source = fields["args"]
        assert len(source) == 1 and Path(source[0]).resolve() == SOURCE_ENTRY
        fields["args"] = ["-I", str(portable / "launch.py")]
        fields["cwd"] = str(tmp_path)
        env = fields.get("env") or {}
        fields["env"] = {
            key: value for key, value in env.items()
            if not key.startswith("PYTHON") and key != "CHEM_COMPUTE_REPO_ROOT"
        }
        launches.append(fields["args"])
        return original(*args, **fields)

    monkeypatch.setattr(mcp, "StdioServerParameters", installed_parameters)
    if getattr(module, "StdioServerParameters", None) is original:
        monkeypatch.setattr(module, "StdioServerParameters", installed_parameters)
    getattr(module, test_name)(tmp_path, **kwargs)
    assert launches
