"""Replay selected existing scientific fixtures through the installed launch command."""

import asyncio
import importlib
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
SOURCE_ENTRY = ROOT / "tools/mcp/chem_mcp_server.py"


def test_source_skill_templates_match_live_catalog(tmp_path):
    import _mcp_test_helpers as helpers
    from mcp.client.stdio import stdio_client
    from tools.portable_install_smoke import SOURCE_ENTRY as source_bootstrap
    from tools.portable_install_smoke import bind_template, catalog, skill_bindings

    from mcp import ClientSession, StdioServerParameters

    skills = ROOT / ".codex" / "skills"
    tool = "ml_train_evaluate_predictions"
    case = "supported-intervals"
    skill = "chem-ml-real-compute-runbook"
    example = helpers.skill_example(skill, tool, case=case, skills_root=skills)
    request = bind_template(skill, tool, case, example)["request"]
    assert request["feature_matrix"]["samples"] == list(request["interval_contexts"])
    assert example["request"]["feature_matrix"] == {}

    async def verify():
        args = StdioServerParameters(
            command=sys.executable, args=["-I", "-c", source_bootstrap, str(ROOT)],
            cwd=str(tmp_path), env={
                "CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path),
                "CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path),
                "CHEM_COMPUTE_TASK_AUTHORITY_DSN": "",
            },
        )
        async with stdio_client(args) as streams, ClientSession(*streams) as session:
            snapshot, _ = await catalog(session)
            assert skill_bindings(snapshot, skills, skills, helpers)["templates_bound"] > 0

    asyncio.run(verify())


def test_skill_batch_checks_each_item_with_shared_arguments(tmp_path):
    import _mcp_test_helpers as helpers
    from tools.portable_install_smoke import skill_bindings

    skill = tmp_path / "sample"
    skill.mkdir()
    snapshot = {
        "public": {"chem_compute_call_tool": {"inputSchema": {}}},
        "rows": {"domain": {"example": {
            "canonical_name": "example",
            "inputSchema": {"required": ["shared", "value"], "properties": {"value": {"type": "number"}}},
        }}},
    }
    args = {
        "server": "domain", "tool": "example", "arguments": {"shared": True},
        "batch": [{"arguments": {"value": 1}}, {"arguments": {"value": 2}}],
    }

    def verify():
        (skill / "SKILL.md").write_text(
            "```json mcp=example\n" + json.dumps(args) + "\n```\n", encoding="utf-8"
        )
        return skill_bindings(snapshot, tmp_path, tmp_path, helpers)

    assert verify()["examples"] == 1
    args["batch"][1]["arguments"]["value"] = "bad"
    with pytest.raises(AssertionError, match="bad"):
        verify()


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
        launch = str(portable / "launch.py")
        if source[:1] == ["-c"]:
            # MLP injects a crash before runpy starts the server. Import the hook
            # from this release only, without writing bytecode into its manifest.
            assert module_name == "ml.tests.test_mlp_workflow" and source[2:] == ["-I", launch]
            bootstrap = (
                "import sys\nfrom pathlib import Path\n"
                "root = Path(sys.argv[1]).parent\n"
                "sys.path[:0] = list(map(str, sorted((root/'packages').glob('*/src'))))\n"
                "import chem_compute_ml\n"
                "assert Path(chem_compute_ml.__file__).resolve().is_relative_to(root)\n"
            )
            fields["args"] = ["-I", "-B", "-c", bootstrap + source[1], launch]
        else:
            assert len(source) == 1 and Path(source[0]).resolve() == SOURCE_ENTRY
            fields["args"] = ["-I", launch]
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
