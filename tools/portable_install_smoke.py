"""Cross-platform relocated MCP install/activation/readback acceptance."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
SOURCE_ENTRY = """import runpy, sys
from pathlib import Path
root = Path(sys.argv[1])
runtime = root / "tools" / "mcp"
sys.path[:0] = [str(runtime), str(root), *map(str, sorted((root / "packages").glob("*/src")))]
sys.dont_write_bytecode = True
sys.argv = [str(runtime / "chem_mcp_server.py")]
runpy.run_path(sys.argv[0], run_name="__main__")
"""
DISCOVER = "chem_compute_list_tools"


def encoded(data):
    return json.dumps(data, sort_keys=True, separators=(",", ":")).encode()


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def make_test_revision(release):
    """Change one inert Python comment in a private release to exercise version switching."""
    relative = "tools/mcp/runtime_probe.py"
    path = release / relative
    updated = path.read_bytes() + b"\n# portable smoke revision\n"
    path.write_bytes(updated)
    manifest_path = release / "install-manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["files"][relative] = {
        "sha256": hashlib.sha256(updated).hexdigest(), "bytes": len(updated),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


async def call(session, tool, params, *, text_full=True, metrics=None):
    response = await session.call_tool(tool, params)
    assert not response.isError, (tool, params, response.content)
    payload = response.structuredContent
    assert isinstance(payload, dict), (tool, response.content)
    assert len(response.content) == 1 and response.content[0].type == "text"
    text = response.content[0].text
    if text_full:
        assert json.loads(text) == payload, tool
    if metrics is not None:
        metrics["calls"] += 1
        metrics["response_bytes"] += len(encoded(response.model_dump(mode="json")))
    return payload


async def catalog(session):
    metrics = {"calls": 0, "response_bytes": 0}
    start = perf_counter()
    init = await session.initialize()
    initialized = perf_counter()
    tools = await session.list_tools()
    assert tools.nextCursor is None, "unexpected pagination for public tools/list"
    first_list = perf_counter()
    public = {tool.name: tool.model_dump(mode="json") for tool in tools.tools}
    domains = await call(session, "chem_compute_list_servers", {}, metrics=metrics)
    assert domains["status"] == "ok" and domains["servers"]
    rows = {}
    for server in ["compute", *domains["servers"]]:
        params = {"server": server, "detail": "full", "limit": 32, "text_mode": "summary"}
        combined = {}
        while params:
            current = await call(session, DISCOVER, params, text_full=False, metrics=metrics)
            assert current["status"] == "ok", (params, current.get("error"))
            for item in current["tools"]:
                name = item["canonical_name"]
                assert name not in combined, (server, name)
                assert {"inputSchema", "outputSchema", "defaults", "examples",
                        "compatibility_aliases", "schema_version"} <= item.keys(), (server, name)
                # Tokens intentionally bind a deployment's absolute scope and runtime identity.
                combined[name] = {key: value for key, value in item.items() if key != "schema_version"}
            cursor = current.get("next_call")
            params = {**cursor["arguments"], "text_mode": "summary"} if cursor else None
        assert len(combined) == current["available_tool_count"], server
        rows[server] = combined
    snapshot = {
        "identity": init.model_dump(mode="json"),
        "public": public, "domains": domains, "rows": rows,
    }
    metrics.update({
        "initialize_seconds": initialized - start,
        "first_list_seconds": first_list - initialized,
        "catalog_seconds": perf_counter() - first_list,
        "catalog_sha256": hashlib.sha256(encoded(snapshot)).hexdigest(),
        "domain_tools": sum(map(len, rows.values())),
        "domain_count": len(domains["servers"]),
    })
    return snapshot, metrics


def skill_links(skills_root):
    import re
    from urllib.parse import unquote

    skills_root = skills_root.resolve()
    links = set()
    for path in skills_root.rglob("*.md"):
        rel = path.relative_to(skills_root).as_posix()
        for raw in re.findall(r"\]\(([^()\s]+)\)", path.read_text(encoding="utf-8")):
            target = unquote(raw.split("#", 1)[0])
            if not target or ":" in target or target.startswith("/"):
                continue
            destination = (path.parent / target).resolve(strict=True)
            assert destination.is_relative_to(skills_root), (rel, target)
            links.add((rel, target))
    return links


def assert_same_catalog(expected, actual):
    for field in ("identity", "public", "domains"):
        assert actual[field] == expected[field], (field, actual[field] if field == "identity" else None)
    assert actual["rows"].keys() == expected["rows"].keys()
    for server, rows in expected["rows"].items():
        installed = actual["rows"][server]
        assert installed.keys() == rows.keys(), (server, installed.keys() ^ rows.keys())
        for name, expected_row in rows.items():
            assert installed[name].keys() == expected_row.keys(), (server, name)
            different = [
                key for key, value in expected_row.items() if installed[name][key] != value
            ]
            assert not different, (server, name, different)


def bind_template(skill, tool, case, arguments):
    """Fill documented runtime inputs solely to verify JSON Schema binding."""
    def bind(value):
        if isinstance(value, str) and value.startswith("<") and value.endswith(">"):
            label = value.lower().replace("-", "").replace("_", "")
            return "a" * 64 if "sha256" in label else value
        if isinstance(value, dict):
            return {field: bind(item) for field, item in value.items()}
        if isinstance(value, list):
            return [bind(item) for item in value]
        return value

    bound = bind(arguments)
    if skill == "chem-vasp-real-compute-runbook" and tool in {
        "sumo_band_dos_render", "pyprocar_band_dos_render", "critic2_run_and_parse"
    }:
        bound.setdefault("workdir", "/example/fixture")
        def source(name):
            return {"id": name, "path": name, "source_sha256": "a" * 64}

        if "doscar" in bound:
            bound["doscar"].setdefault("source", source("DOSCAR"))
            bound["doscar"].setdefault("structure", source("CONTCAR"))
        if "observation" in bound:
            name = "PROCAR" if tool == "pyprocar_band_dos_render" else "CHGCAR"
            bound["observation"].setdefault("source", source(name))
        if "dataset" in bound:
            bound["dataset"].setdefault("components", ["occupied"])
            bound["dataset"].setdefault("files", {"test": {"directory": "."}})
        if "dos_batch" in bound:
            bound["dos_batch"].setdefault("samples", [source("vasprun.xml")])
            bound["dos_batch"].setdefault("selections", [{"site": "cell", "orbital": "total"}])
            bound["dos_batch"].setdefault("window_ev", [-0.5, 0.5])
            bound["dos_batch"].setdefault("near_fermi_ev", 0.25)
    if tool == "ml_train_evaluate_predictions" and case == "candidate-explanation":
        bound["request"]["candidate_explanation"].setdefault("feature_matrices", [])
        matrices = bound["request"]["candidate_explanation"]["feature_matrices"]
        if not matrices:
            matrices.append({
                "samples": ["left", "right"],
                "columns": [{"name": "states"}],
                "values": [[1.0], [2.0]],
                "provenance": [{}, {}],
                "missing_reasons": [[None], [None]],
                "reference": "E-E_F per sample",
                "normalization": "cell or sum of selected atoms",
                "width": "weighted standard deviation",
                "window_ev": [-1.0, 1.0],
                "near_fermi_ev": [-0.5, 0.5],
                "imputed": False,
                "method_compatibility_verified": False,
                "selections": [],
            })
    if tool == "ml_train_evaluate_predictions" and case == "candidate-ranking":
        candidates = bound["request"]["candidate_explanation"]["candidates"]
        if not candidates:
            candidates.append({"sample_id": "left", "values": [1.0, 2.0, 3.0]})
    return bound


def skill_bindings(snapshot, source_root, installed_root, helpers):
    from jsonschema import validate

    source_keys = helpers.skill_example_keys(source_root)
    assert source_keys and source_keys == helpers.skill_example_keys(installed_root)
    assert skill_links(source_root) == skill_links(installed_root)
    by_tool = {
        item["canonical_name"]: item
        for rows in snapshot["rows"].values() for item in rows.values()
    }
    failures = []
    bound_count = 0

    for skill, tool, case in source_keys:
        source_args = helpers.skill_example(skill, tool, case=case, skills_root=source_root)
        assert source_args == helpers.skill_example(skill, tool, case=case, skills_root=installed_root)
        args = bind_template(skill, tool, case, source_args)
        bound_count += args != source_args
        try:
            if "server" in args and "tool" in args:
                validate(args, snapshot["public"]["chem_compute_call_tool"]["inputSchema"])
                definition = snapshot["rows"][args["server"]][tool]
                validate(args["arguments"], definition["inputSchema"])
            else:
                validate(args, by_tool[tool]["inputSchema"])
        except Exception as exc:
            failures.append(
                f"{skill}/{tool}/{case}: {getattr(exc, 'json_path', '')} "
                f"{getattr(exc, 'message', exc)}"
            )
    assert not failures, "\n".join(failures)
    return {"examples": len(source_keys), "templates_bound": bound_count}


async def exercise_read_only(session, helpers, skill_root, project, *, source_version=None):
    def example(skill, tool, case=None):
        return helpers.skill_example(skill, tool, case=case, skills_root=skill_root)

    orchestration = "chem-real-compute-orchestration"
    schema_input = example(orchestration, DISCOVER, "grouped-schema-reuse")
    current = await call(session, DISCOVER, schema_input)
    assert current["status"] == "ok" and len(current["tools"]) == 2
    if source_version is not None:
        foreign = await call(session, DISCOVER, {**schema_input, "if_schema_version": source_version})
        assert not foreign["not_modified"] and foreign["tools"] == current["tools"]
    short_input = example(orchestration, DISCOVER, "structured-schema-reuse")
    short = await call(session, DISCOVER, short_input, text_full=False)
    complete = await call(session, DISCOVER, {**short_input, "text_mode": "full"})
    assert short["tools"] == complete["tools"]

    mesh_args = example("chem-vasp-real-compute-runbook", "vasp_kpoints_plan")
    mesh = await call(session, "chem_compute_call_tool", mesh_args)
    assert mesh["result"]["mode"] == "Gamma" and mesh["result"]["mesh"] == [3, 3, 1]
    assert not mesh["can_promote_to_success"]
    invalid_mesh = {**mesh_args, "arguments": {**mesh_args["arguments"], "mesh": [0, 3, 1]}}
    rejected = await call(session, "chem_compute_call_tool", invalid_mesh)
    assert rejected["result_status"] != "ok"
    recovered = await call(session, "chem_compute_call_tool", mesh_args)
    assert recovered["result_status"] == mesh["result_status"]
    assert recovered["result"] == mesh["result"]
    mesh_row = next(row for row in current["tools"] if row["canonical_name"] == mesh_args["tool"])
    alias_args = {**mesh_args, "tool": mesh_row["compatibility_aliases"][0]}
    alias = await call(session, "chem_compute_call_tool", alias_args)
    assert alias["result_status"] == mesh["result_status"] and alias["result"] == mesh["result"]

    tasks = await call(session, "chem_compute_project_tasks", {"project_root": str(project)})
    blocked = await call(session, "chem_compute_project_status", {"project_root": str(project)})
    assert tasks["status"] == "ok" and blocked["status"] == "blocked"
    assert blocked["blockers"] == ["task_id_invalid"] and not blocked["claim_release_allowed"]
    return schema_input, current["schema_version"], tasks


async def exercise_kinetics(session, helpers, skill_root, snapshot):
    from jsonschema import validate

    tool = "chem_compute_campaign_plan_followups"
    args = helpers.skill_example(
        "chem-reaction-kinetics", tool, case="spatial_adsorption", skills_root=skill_root
    )
    validate(args, snapshot["public"][tool]["inputSchema"])
    partial = await call(session, tool, args)
    assert partial["status"] == "partial"
    checkpoint = partial["required_followups"][0]["checkpoint"]
    handoff = args["task"]["handoff"]
    handoff["options"].update(event_budget=1000, include_checkpoint=True)
    full = await call(session, tool, args)
    handoff["checkpoint"] = {**checkpoint, "replicas": []}
    failed = await call(session, tool, args)
    assert failed["status"] == "BLOCK"
    handoff["checkpoint"] = checkpoint
    recovered = await call(session, tool, args)
    assert recovered["status"] == "ok"
    result = recovered["required_followups"][0]
    assert result["scientific_qualification"] == "not_evaluated"
    assert result["windows"] == full["required_followups"][0]["windows"]
    assert result["checkpoint"] == full["required_followups"][0]["checkpoint"]
    return result["windows"]


async def smoke(base: Path):
    from mcp.client.stdio import stdio_client

    from mcp import ClientSession, StdioServerParameters

    if base.exists():
        raise ValueError("smoke_destination_must_be_new")
    base.mkdir(parents=True)
    installer = load("portable_installer_smoke", ROOT / "tools/mcp/install_portable_mcp.py")
    manager = load("portable_manager_smoke", ROOT / "tools/mcp/manage_portable_mcp.py")
    codex_install = load("codex_install_smoke", ROOT / "tools/codex_install.py")
    parity = load("portable_parity_smoke", ROOT / "tools/mcp/runtime_parity.py")
    helpers = load("portable_skill_examples", ROOT / "packages/chem_compute_core/tests/_mcp_test_helpers.py")
    original = installer.install(base / "original")
    moved = base / "relocated source snapshot"
    original.rename(moved)
    second = installer.install(base / "second")
    verification = codex_install.verify_install(second)
    assert verification["status"] == "verified", verification
    assert verification["integrity_verified"] is True
    assert verification["manifest_integrity_verified"] is True
    assert verification["installed_integrity_verified"] is True
    assert verification["runtime_imports_verified"] is True
    assert verification["runtime_handshake_verified"] is False
    assert verification["runtime_handshake_status"] == "not_checked"

    env = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith("CHEM_")
        and key not in {"PYTHONPATH", "XDG_DATA_HOME", "LOCALAPPDATA", "APPDATA"}
    }
    home = base / "temporary-home"
    home.mkdir()
    env["HOME"] = str(home)
    if os.name == "nt":
        env["USERPROFILE"] = str(home)
        env["LOCALAPPDATA"] = str(home / "AppData" / "Local")
    elif sys.platform.startswith("linux"):
        env["XDG_DATA_HOME"] = str(home / ".local" / "share")

    original_bytecode_flag = sys.dont_write_bytecode
    try:
        sys.dont_write_bytecode = True
        installed_client = load(
            "installed_project_client_smoke",
            moved / "packages" / "chem_compute_cli" / "src" / "chem_compute_cli" / "project_client.py",
        )
    finally:
        sys.dont_write_bytecode = original_bytecode_flag
    runtime = installed_client.resolve_manager_root(environ=env, home=home)
    manager.activate(runtime, moved, Path(sys.executable))
    project = base / "project"
    project.mkdir()
    evidence = base / "evidence"
    evidence.mkdir()
    env["CHEM_COMPUTE_EVIDENCE_ROOT"] = str(evidence)
    env["CHEM_COMPUTE_PROJECT_ROOT"] = str(project)
    source_skills = ROOT / ".codex" / "skills"
    installed_skills = moved / "skills"
    source_params = StdioServerParameters(
        command=sys.executable, args=["-I", "-c", SOURCE_ENTRY, str(ROOT)], env=env,
        cwd=str(project),
    )
    async with stdio_client(source_params) as streams, ClientSession(*streams) as session:
        source_catalog, source_metrics = await catalog(session)
        _, source_version, _ = await exercise_read_only(session, helpers, source_skills, project)
        source_windows = await exercise_kinetics(session, helpers, source_skills, source_catalog)
    params = StdioServerParameters(
        command=sys.executable,
        args=["-I", str(moved / "launch.py")],
        env=env,
        cwd=str(project),
    )
    async with stdio_client(params) as streams, ClientSession(*streams) as session:
        installed_catalog, installed_metrics = await catalog(session)
        assert_same_catalog(source_catalog, installed_catalog)
        names = list(installed_catalog["public"])
        assert "chem_compute_project_cancel" in names
        assert "chem_compute_project_tasks" in names
        schema_input, installed_version, outcome = await exercise_read_only(
            session, helpers, installed_skills, project, source_version=source_version
        )
        installed_windows = await exercise_kinetics(session, helpers, installed_skills, installed_catalog)
        assert installed_windows == source_windows
    examples = skill_bindings(source_catalog, source_skills, installed_skills, helpers)
    source_origin = parity.probe_new_process(ROOT / "tools" / "mcp")
    installed_origin = parity.probe_new_process(moved)
    assert source_origin["status"] == "ok" and installed_origin == source_origin
    assert source_origin["router_module"] == "tools/mcp/chem_mcp_server.py"
    assert source_origin["core_module"] == "packages/chem_compute_core/src/chem_compute_core/__init__.py"
    active = params.model_copy(update={"args": ["-I", str(runtime / "launch_active.py")]})
    async with stdio_client(active) as streams, ClientSession(*streams) as session:
        init = await session.initialize()
        assert init.model_dump(mode="json") == source_catalog["identity"]
        assert [tool.name for tool in (await session.list_tools()).tools] == names
        cached = await call(session, DISCOVER, {**schema_input, "if_schema_version": installed_version})
        assert cached["not_modified"] and not cached["tools"]
        if hasattr(os, "geteuid") and hasattr(os, "O_NOFOLLOW"):
            assert cached.get("schema_cache_hits") == 2
        make_test_revision(second)
        await asyncio.to_thread(manager.activate, runtime, second, Path(sys.executable))
        async with stdio_client(active) as new_streams, ClientSession(*new_streams) as new_session:
            revised = await new_session.initialize()
            assert revised.serverInfo.version != init.serverInfo.version
            assert [tool.name for tool in (await new_session.list_tools()).tools] == names
            refreshed = await call(
                new_session, DISCOVER, {**schema_input, "if_schema_version": installed_version}
            )
            assert not refreshed["not_modified"] and refreshed["tools"]
            previous = await call(
                session, DISCOVER, {**schema_input, "if_schema_version": installed_version}
            )
            assert previous["not_modified"]
            await asyncio.to_thread(manager.rollback, runtime)
            assert await new_session.send_ping()
    async with stdio_client(active) as streams, ClientSession(*streams) as session:
        restored = await session.initialize()
        assert restored.serverInfo.version == init.serverInfo.version
    request = base / "tasks-request.json"
    request.write_text(json.dumps({"project_root": str(project)}), encoding="utf-8")
    cli = subprocess.run(
        [
            sys.executable,
            "-I",
            str(runtime / "launch_active.py"),
            "--cli",
            "project",
            "tasks",
            "--request",
            str(request),
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert cli.returncode == 0, cli.stderr
    cli_result = json.loads(cli.stdout)
    assert cli_result.get("status") == "ok" or not cli_result.get("isError", True)
    receipt = {
        "status": "ok",
        "platform": sys.platform,
        "python": sys.version,
        "relocated_release": str(moved),
        "runtime": str(runtime),
        "server_version": init.serverInfo.version,
        "upgraded_server_version": revised.serverInfo.version,
        "rollback_server_version": restored.serverInfo.version,
        "tool_count": len(names),
        "codex_verify": verification,
        "runtime_handshake": {
            "initialize_verified": True,
            "list_tools_verified": True,
            "tool_count": len(names),
        },
        "source_catalog": source_metrics,
        "installed_catalog": installed_metrics,
        "skill_examples_checked": examples,
        "load_origin": installed_origin,
        "tasks_result": outcome,
        "installed_cli": cli_result,
        "diagnosis": manager.diagnose(moved, Path(sys.executable)),
    }
    (base / "receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {"receipt": str(base / "receipt.json"), "status": "ok", "tool_count": len(names)}
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    asyncio.run(smoke(args.output))
