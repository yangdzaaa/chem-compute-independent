"""Replay selected existing scientific fixtures through the installed launch command."""

import asyncio
import hashlib
import importlib
import json
import os
import sys
from pathlib import Path
from time import perf_counter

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
    request = bind_template(skill, tool, example)["request"]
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


@pytest.mark.parametrize("case", ["optuna-grouped-tuning", "tree-shap", "sissopp-grouped-fit"])
def test_source_and_portable_ml_skill_recovery(portable, tmp_path, case, record_property):
    import _mcp_test_helpers as helpers
    from jsonschema import validate
    from mcp.client.stdio import stdio_client
    from tools.portable_install_smoke import ML_REGRESSION, bind_template, call
    from tools.portable_install_smoke import SOURCE_ENTRY as source_bootstrap

    from mcp import ClientSession, StdioServerParameters

    skill = "chem-ml-real-compute-runbook"
    env = {
        "CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path), "CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path),
        "CHEM_COMPUTE_TASK_AUTHORITY_DSN": "", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
        "VECLIB_MAXIMUM_THREADS": "1",
    }
    if case == "sissopp-grouped-fit":
        for key in ("CHEM_COMPUTE_SISSOPP_EXECUTABLE", "CHEM_COMPUTE_SISSOPP_SHA256"):
            if not os.environ.get(key):
                pytest.skip("configure a native SISSO++ executable and an independently retained digest")
            env[key] = os.environ[key]
    else:
        pytest.importorskip("optuna" if case == "optuna-grouped-tuning" else "shap", exc_type=ImportError)

    async def run(entrypoint, skills_root):
        metrics = {"calls": 0, "response_bytes": 0}
        started = perf_counter()
        args = bind_template(
            skill, ML_REGRESSION,
            helpers.skill_example(skill, ML_REGRESSION, case=case, skills_root=skills_root),
        )
        args["project_root"] = str(tmp_path)
        request = args["request"]
        params = StdioServerParameters(command=sys.executable, args=entrypoint, env=env, cwd=tmp_path)
        async with stdio_client(params) as streams, ClientSession(*streams) as session:
            identity = (await session.initialize()).serverInfo.version
            servers = await call(session, "chem_compute_list_servers", {"compact": True}, metrics=metrics)
            assert "ml-train" in servers["servers"] and servers["server_version"] == identity
            schema = (await call(session, "chem_compute_list_tools", {
                "server": "ml-train", "tool": ML_REGRESSION, "detail": "full",
            }, metrics=metrics))["tools"][0]["inputSchema"]

            async def invoke(body):
                arguments = {**args, "request": body}
                validate(arguments, schema)
                result = await call(session, "chem_compute_call_tool", {
                    "server": "ml-train", "tool": ML_REGRESSION, "arguments": arguments,
                }, metrics=metrics)
                return result["result"]

            if case == "optuna-grouped-tuning":
                failed = await invoke({**request, "tuning": {**request["tuning"], "timeout_seconds": 1e-10}})
                assert "tuning_time_budget_exhausted" in failed["blockers"]
                checkpoint = failed["receipt"]
                resumed = await invoke({**request, "export_model": True, "tuning": {
                    **request["tuning"], "resume": checkpoint["tuning_checkpoint"],
                    "expected_resume_sha256": checkpoint["tuning_checkpoint_sha256"],
                }})
                fitted = await invoke({**request, "export_model": True})
                assert fitted["status"] == resumed["status"] == "ok", (fitted, resumed)
                fit = fitted["receipt"]
                assert fit["artifact_sha256"] == resumed["receipt"]["artifact_sha256"]
                assert all(row["outer_labels_used"] is False for row in fit["tuning"])
                result = (fit["artifact_sha256"], fit["metrics"])
            elif case == "tree-shap":
                training = await invoke(request["regression"])
                assert training["status"] == "ok", training
                reference = training["receipt"]
                pinned = {**request, "regression_receipt": reference}
                failed = await invoke({**pinned, "expected_regression_receipt_sha256": "0" * 64})
                assert "regression_receipt_digest_mismatch" in failed["message"]
                digest = hashlib.sha256(json.dumps(reference, sort_keys=True, allow_nan=False).encode())
                recovered = await invoke({
                    **pinned, "expected_regression_receipt_sha256": digest.hexdigest(),
                })
                assert recovered["status"] == "ok", recovered.get("message")
                receipt = recovered["receipt"]
                (local,) = receipt["local"]
                assert local["sample_id"] == request["local_sample_ids"][0]
                assert local["method"] == "tree_shap"
                assert receipt["target"]["unit"] == "eV"
                assert receipt["scope_evidence"]["scientific_qualification"] == "not_assessed"
                assert local["baseline"] + sum(local["contributions"].values()) == pytest.approx(
                    local["prediction"], abs=local["additivity_tolerance"]
                )
                result = local
            else:
                training = await invoke(request)
                assert training["status"] == "ok", training
                fit = training["receipt"]
                assert fit["model_family_version"] == "1.2.6"
                assert fit["metrics"]["mae"] < 1e-10
                replay = {
                    "operation": "predict_grouped_v1", "artifact": fit["artifact"],
                    "features": request["features"],
                    "candidates": [{"sample_id": "held-out", "values": [3.5, 2.5]}],
                }
                failed = await invoke({**replay, "expected_sha256": "0" * 64})
                assert "artifact_digest" in failed["message"]
                recovered = await invoke({**replay, "expected_sha256": fit["artifact_sha256"]})
                assert recovered["status"] == "ok", recovered
                (row,) = recovered["receipt"]["predictions"]
                assert row["sample_id"] == "held-out"
                assert row["prediction"] == pytest.approx(2.75 * 3.5 * 2.5)
                result = (fit["metrics"], row)
        return identity, schema, result, {**metrics, "seconds": perf_counter() - started}

    source = asyncio.run(run(["-I", "-c", source_bootstrap, str(ROOT)], ROOT / ".codex/skills"))
    installed = asyncio.run(run(["-I", str(portable / "launch.py")], portable / "skills"))
    assert source[:3] == installed[:3]
    record_property("source", json.dumps(source[3]))
    record_property("installed", json.dumps(installed[3]))


@pytest.mark.parametrize(
    ("module_name", "test_name", "kwargs"),
    [
        ("md.tests.test_interface_stdio", "test_router", {}),
        (
            "md.tests.test_aimd_mcp",
            "test_aimd_native_sidecar_watermark_resumes_once_across_processes",
            {"engine": "vasp"},
        ),
        (
            "md.tests.test_aimd_mcp",
            "test_aimd_native_sidecar_watermark_resumes_once_across_processes",
            {"engine": "cp2k"},
        ),
        ("md.tests.test_aimd_mcp", "test_aimd_tool_selection_to_mlp_and_project_scope", {}),
        ("ml.tests.test_mlp_workflow", "test_source_stdio_mlp_full_workflow", {}),
    ],
    ids=["md-interface", "aimd-native-replay", "aimd-cp2k-replay", "aimd-mlp-bridge", "mlp-scoring-shards"],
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
        elif source == ["-I", launch]:
            # The shared router helper already selected this portable release.
            # Preserve its isolated interpreter arguments instead of treating
            # the launch script as a source-tree entrypoint.
            fields["args"] = source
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
    if kwargs.get("engine") == "cp2k":
        # The crash-injection worker is started directly by the AIMD fixture.
        monkeypatch.setenv("PYTHONPATH", os.pathsep.join(map(str, (portable / "packages").glob("*/src"))))
    getattr(module, test_name)(tmp_path, **kwargs)
    assert launches
