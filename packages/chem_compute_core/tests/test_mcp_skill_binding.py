"""Exercise deployment identity and Skill examples without a user profile."""

import asyncio
import hashlib
import json
import os
import sys
from pathlib import Path
from time import perf_counter

import _mcp_test_helpers as helpers
import pytest
from tools import codex_install
from tools.mcp import runtime_parity
from tools.portable_install_smoke import (
    DISCOVER,
    SOURCE_ENTRY,
    call,
    exercise_skill_discovery,
    skill_bindings,
)


def _launcher(root, payload):
    path = root / "launch.py"
    path.write_text(f"print({json.dumps(payload)!r})\n", encoding="utf-8")
    return path


@pytest.mark.parametrize("error", [{"status": "failed"}, {"error_code": "binding_error"}])
def test_zero_exit_does_not_override_failure(tmp_path, error):
    _launcher(tmp_path, {
        "status": "ok", "server_version": "old", "manifest_integrity_verified": True,
        "installed_integrity_verified": True, "runtime_imports_verified": True, **error,
    })
    verification = codex_install.verify_install(tmp_path)
    assert verification["status"] == "needs_attention"
    assert verification["integrity_verified"] and not verification["runtime_handshake_verified"]
    probe = runtime_parity.probe_new_process(tmp_path)
    assert probe["status"] == "error"
    assert runtime_parity.session_transition("old", probe)["status"] == "fresh_launch_unverified"
    if "error_code" in error:
        assert verification["error_code"] == probe["error_code"] == "binding_error"


@pytest.mark.parametrize("count", [False, True, 0, -1])
def test_legacy_verification_needs_real_file_count(tmp_path, count):
    _launcher(tmp_path, {"status": "ok", "verified_files": count})
    assert codex_install.verify_install(tmp_path)["status"] == "needs_attention"
    _launcher(tmp_path, {"status": "ok", "verified_files": 5})
    assert codex_install.verify_install(tmp_path)["status"] == "verified"


def test_mismatched_and_partial_probe_evidence(tmp_path):
    payload = {"server_version": "same", "runtime_root": str(tmp_path / "other/tools/mcp")}
    _launcher(tmp_path, payload)
    probe = runtime_parity.probe_new_process(tmp_path, include_origin=True, include_binding=True)
    assert probe["status"] == "error" and probe["error_code"] == "runtime_probe_origin_mismatch"
    launcher = tmp_path / "launch_active.py"
    state = {"version": "chem.compute.active-release.v1", "current": {
        "release": str(tmp_path), "python": "/usr/bin/python", "release_id": "a",
    }}
    (tmp_path / "active-release.json").write_text(json.dumps(state))
    _launcher(tmp_path, {**payload, "probed_release": {"release": str(tmp_path)}}).rename(launcher)
    probe = runtime_parity.probe_new_process(launcher, include_origin=True, include_binding=True)
    assert runtime_parity.session_transition("same", probe)["status"] == "fresh_launch_unverified"


def test_probe_cross_checks_observed_root_and_pointer(tmp_path):
    current = {
        "release": str(tmp_path / "active"), "python": "/usr/bin/python",
        "release_id": "a", "manifest_sha256": "a" * 64,
    }
    (tmp_path / "active-release.json").write_text(json.dumps({
        "version": "chem.compute.active-release.v1", "current": current,
    }))
    launcher = _launcher(tmp_path, {
        "server_version": "same", "probed_release": current,
        "runtime_root": str(tmp_path / "other/tools/mcp"),
    }).rename(tmp_path / "launch_active.py")
    probe = runtime_parity.probe_new_process(launcher, include_origin=True, include_binding=True)
    assert runtime_parity.session_transition("same", probe)["status"] == "fresh_launch_unverified"


def _skill(root: Path, body: str):
    path = root / "example/SKILL.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body, encoding="utf-8")
    return path


@pytest.mark.parametrize("bad", [
    '  ```json mcp=foo\n{}\n```',
    '```json  mcp=foo\n{}\n```',
    '```json mcp=foo\n{"execute":true,"execute":false}\n```',
    '```json mcp=foo\n{"x":NaN}\n```',
])
def test_inventory_cannot_silently_skip_or_rewrite_example(tmp_path, bad):
    _skill(tmp_path, '```json mcp=good\n{}\n```\n' + bad)
    with pytest.raises((ValueError, AssertionError), match=r"SKILL\.md"):
        helpers.skill_example_inventory(tmp_path, Path.read_text)


def test_single_example_cannot_cross_documents(tmp_path):
    entry = _skill(tmp_path, '```json mcp=foo\n{}\n')
    refs = entry.parent / "references"
    refs.mkdir()
    (refs / "workflows.md").write_text("```\n")
    with pytest.raises(ValueError, match="unclosed"):
        helpers.skill_example("example", "foo", skills_root=tmp_path)


def test_named_lookup_reuses_only_unchanged_documents_and_fresh_arguments(tmp_path, monkeypatch):
    body = '```json mcp=read\n{"args":[1]}\n```\n'
    entry = _skill(tmp_path, body)
    workflow = entry.parent / "references/workflows.md"
    workflow.parent.mkdir()
    workflow.write_text("none")
    reads = []
    original = Path.read_text

    def count(path, *args, **kwargs):
        reads.append(path)
        return original(path, *args, **kwargs)

    def lookup():
        return helpers.skill_example("example", "read", skills_root=tmp_path)

    monkeypatch.setattr(Path, "read_text", count)
    lookup()["args"].append(2)
    assert lookup() == {"args": [1]}
    assert reads == [entry, workflow]
    replacement = entry.with_suffix(".new")
    replacement.write_text(body.replace("[1]", "[2]"))
    replacement.replace(entry)
    assert lookup() == {"args": [2]}
    assert reads == [entry, workflow, entry]
    workflow.write_text(body)
    with pytest.raises(AssertionError, match="exactly one"):
        lookup()
    assert reads[-1] == workflow
    workflow.unlink()
    assert lookup() == {"args": [2]}
    entry.unlink()
    with pytest.raises(FileNotFoundError):
        lookup()


def test_skill_prose_drift_without_changed_arguments(tmp_path):
    body = "\n```json mcp=read\n{}\n```\n"
    source, installed = tmp_path / "source", tmp_path / "installed"
    _skill(source, "Current procedure" + body)
    _skill(installed, "Retired procedure" + body)
    snapshot = {"rows": {"one": {"read": {"inputSchema": {}}}}}
    with pytest.raises(AssertionError, match=r"example/SKILL\.md"):
        skill_bindings(snapshot, source, installed, helpers)
    _skill(installed, "Current procedure" + body)
    assert skill_bindings(snapshot, source, installed, helpers)["examples"] == 1


def test_install_verifier_rejects_success_from_other_release(tmp_path):
    _launcher(tmp_path, {"status": "ok", "verified_files": 30, "release_root": str(tmp_path / "old")})
    report = codex_install.verify_install(tmp_path)
    assert report["status"] == "needs_attention"
    assert report["error_code"] == "verification_release_mismatch"
    assert not report["installed_integrity_verified"]


def test_portable_examples_pin_manifest_and_refresh_on_activation(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    (root / "launch_active.py").touch()
    monkeypatch.setenv("CHEM_COMPUTE_TEST_PORTABLE_ROOT", str(root))
    state = root / "active-release.json"
    manifest_reads = []
    read = Path.read_bytes

    def count(path):
        if path.name == "install-manifest.json":
            manifest_reads.append(path)
        return read(path)

    monkeypatch.setattr(Path, "read_bytes", count)
    for name in ("current", "next"):
        release = root / name
        _skill(release / "skills", f'```json mcp=read\n{{"value":"{name}"}}\n```\n')
        data = json.dumps({"release_id": name}).encode()
        (release / "install-manifest.json").write_bytes(data)
        current = {"release": str(release), "release_id": name, "manifest_sha256": hashlib.sha256(data).hexdigest()}
        state.write_text(json.dumps({"version": "chem.compute.active-release.v1", "current": current}))
        for _ in range(2):
            assert helpers.skill_example("example", "read") == {"value": name}
    assert len(manifest_reads) == 2
    (release / "install-manifest.json").write_bytes(data + b" ")
    with pytest.raises(AssertionError, match="manifest"):
        helpers.skill_example("example", "read")
    (release / "install-manifest.json").write_bytes(data)
    assert helpers.skill_example("example", "read") == {"value": "next"}


def test_unverified_runtime_cannot_pass_parity(tmp_path, capsys):
    assert runtime_parity.compare_runtime_files(tmp_path / "missing", tmp_path / "empty")["status"] != "match"
    runtime = tmp_path / "tools/mcp"
    runtime.mkdir(parents=True)
    (runtime / "runtime_probe.py").touch()
    payload = {"server_version": "old", "runtime_root": str(runtime)}
    launcher = _launcher(tmp_path, payload)
    assert runtime_parity.main([str(launcher), str(launcher)]) != 0
    report = json.loads(capsys.readouterr().out)
    assert report["runtime_content_match"] is False and report["parity_verified"] is False
    assert report["status"] == "unverified" and report["error_code"] == "runtime_content_unavailable"
    _launcher(tmp_path, {**payload, "status": "failed", "error_code": "missing_dependency"})
    assert runtime_parity.main([str(launcher), str(launcher)]) != 0
    assert json.loads(capsys.readouterr().out)["error_code"] == "missing_dependency"
    _launcher(tmp_path, {**payload, "runtime_content_sha256": "x" * 64})
    assert runtime_parity.probe_new_process(launcher)["error_code"] == "runtime_probe_invalid_digest"
    _launcher(tmp_path, {**payload, "runtime_content_sha256": "a" * 64, "server_version": "v+sha256." + "b" * 12})
    assert runtime_parity.probe_new_process(launcher)["error_code"] == "runtime_probe_version_mismatch"


def test_do_not_certify_misnamed_guides_or_undiscoverable_examples(tmp_path):
    snapshot = {"rows": {"one": {"read": {"inputSchema": {}}}}}
    body = "\n```json mcp=read\n{}\n```\n"
    _skill(tmp_path, "---\nname: another\ndescription: other instance\n---\n" + body)
    with pytest.raises(AssertionError, match="example/SKILL"):
        skill_bindings(snapshot, tmp_path, tmp_path, helpers)
    _skill(tmp_path, "---\nname: example\ndescription: this instance\n---\n" + body)
    orphan = tmp_path / "other/references/case.md"
    orphan.parent.mkdir(parents=True)
    orphan.write_text(body)
    with pytest.raises(AssertionError, match="other/references"):
        skill_bindings(snapshot, tmp_path, tmp_path, helpers)


def test_shared_skill_binding_is_live_bounded_and_never_uses_global_fallback(tmp_path, monkeypatch):
    from _mcp_router_helpers import load_mcp_module

    discovery = load_mcp_module("mcp_discovery")
    root = tmp_path / "shared"
    monkeypatch.setenv("CHEM_COMPUTE_SHARED_SKILLS_ROOT", str(root))
    monkeypatch.setenv("HOME", str(tmp_path))
    _skill(tmp_path / ".codex/skills", "stale")
    assert discovery._skill_binding()["status"] == "unavailable"
    entry = _skill(root, "new")
    assert discovery._skill_binding()["names"] == ["example"]
    entry.unlink()
    assert discovery._skill_binding()["names"] == []
    for index in range(33):
        directory = root / f"local-{index:02d}"
        directory.mkdir()
        (directory / "SKILL.md").touch()
    binding = discovery._skill_binding()
    assert binding["names"] == [f"local-{index:02d}" for index in range(32)]
    assert binding["truncated"] and binding["kind"] == "shared"


MODEL = "chem-scientific-modeling"
QUANTUM = "chem-gaussian-real-compute-runbook"
ML = "chem-ml-real-compute-runbook"
KINETICS = "chem-reaction-kinetics"
ORCHESTRATION = "chem-real-compute-orchestration"


async def _ordinary_project(session, project, kind, previous=None):
    from ase.io import read
    from jsonschema import validate

    start = perf_counter()
    init = await session.initialize()
    metrics = {"calls": 0, "response_bytes": 0}
    binding = await exercise_skill_discovery(
        session, helpers, helpers.ROOT / ".codex/skills", kind, init.serverInfo.version, metrics=metrics,
    )
    first_ms = (perf_counter() - start) * 1000
    root = Path(binding["root"])
    assert {MODEL, QUANTUM, ML, KINETICS, ORCHESTRATION} <= set(binding["names"])

    def sample(skill, tool, case):
        return helpers.skill_example(skill, tool, case=case, skills_root=root)

    requests = [
        sample(MODEL, "structure_build_bulk_with_ase", "cubic_cu"),
        sample(MODEL, "structure_build_slab", "bulk_cut"),
        sample(QUANTUM, "gaussian_render_link1", "oh_chain"),
        sample(KINETICS, "reaction_profile_missing_nodes", "path-evidence"),
        sample(ML, "ml_train_inspect_metrics", "finite_metrics"),
    ]
    selection = {"compute": ["chem_compute_project_tasks"]}
    for server, item in zip(
        ("structure", "structure", "gaussian", "reaction-profile", "ml-train"), requests, strict=True,
    ):
        assert item["server"] == server and set(item) == {"server", "tool", "arguments"}
        selection.setdefault(server, []).append(item["tool"])
    query = {"selections": selection, "detail": "input", "text_mode": "summary"}
    if previous:
        query["if_schema_version"] = previous
    fresh = {"calls": 0, "response_bytes": 0}
    result = await call(session, DISCOVER, query, text_full=False, metrics=fresh)
    assert result["status"] == "ok" and not result["not_modified"]
    definitions = {(r["server"], r["name"]): r["inputSchema"] for r in result["tools"]}
    assert set(definitions) == {(server, name) for server, names in selection.items() for name in names}
    reused = {"calls": 0, "response_bytes": 0}
    query["if_schema_version"] = result["schema_version"]
    cached = await call(session, DISCOVER, query, text_full=False, metrics=reused)
    assert cached["not_modified"] and not cached["tools"]
    assert reused["response_bytes"] < fresh["response_bytes"]
    assert not (project / ".chem-compute/workbench/projection.json").exists()

    async def invoke(item, expected="ok", **values):
        server, name = item["server"], item["tool"]
        args = item["arguments"] | values
        validate(args, definitions[server, name])
        reply = await call(session, "chem_compute_call_tool", {**item, "arguments": args}, text_full=False)
        assert reply["result_status"] == expected, (name, reply.get("result_status"))
        assert reply["can_promote_to_success"] is False
        return reply["result"]

    bulk, slab, link, reaction, ml = requests
    bulk_path, slab_path = project / "POSCAR.bulk", project / "POSCAR.slab"
    await invoke(bulk, output_path=str(bulk_path))
    cu = read(bulk_path, format="vasp")
    assert cu.get_chemical_symbols() == ["Cu"] * 4 and cu.cell.lengths() == pytest.approx([3.6] * 3)
    await invoke(slab, input_path=str(bulk_path), output_path=str(slab_path))
    surface = read(slab_path, format="vasp")
    assert surface.get_chemical_symbols() == ["Cu"] * 8
    z = surface.positions[:, 2]
    assert surface.cell.lengths()[2] - (z.max() - z.min()) == pytest.approx(16.0)
    deck = project / "oh-chain.gjf"
    rendered = await invoke(link, output_path=str(deck))
    assert rendered["output_refs"] == [str(deck)] and rendered["gaussian_normal_termination"] is None
    text = deck.read_text(encoding="utf-8")
    assert text.count("--Link1--") == 1 and "Geom=AllCheck Guess=Read Freq" in text
    missing = await invoke(reaction, "blocked")
    assert missing["status"] == "BLOCK" and missing["missing"] == ["C"]
    nodes = [*reaction["arguments"]["nodes"], {"label": "C", "verified": True, "evidence_ref": "C.log"}]
    complete = await invoke(reaction, nodes=nodes)
    assert complete["status"] == "PASS" and complete["mechanism"] == "not_evaluated"
    path = project / "metrics.json"
    path.write_text('{"metrics":{"rmse":0.02,"mae":0.01}}')
    inspected = await invoke(ml, path=str(path))
    assert inspected["metrics"] == {"rmse": 0.02, "mae": 0.01}
    tasks = sample(ORCHESTRATION, "chem_compute_project_tasks", "task_columns")
    tasks["project_root"] = str(project)
    validate(tasks, definitions["compute", "chem_compute_project_tasks"])
    page = await call(session, "chem_compute_project_tasks", tasks, text_full=False)
    assert page["tasks"] == [] and page["missing_task_ids"] == tasks["task_ids"]
    assert not (project / ".chem-compute/workbench/projection.json").exists()
    return {
        "first_ms": round(first_ms, 2), "version": init.serverInfo.version,
        "schema_version": result["schema_version"], "guides": metrics, "input": fresh, "cached": reused,
        "files": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (bulk_path, slab_path, deck)},
    }


@pytest.mark.skipif(os.name != "posix", reason="managed local deployment")
def test_ordinary_project_guides_across_source_and_manager(tmp_path, record_property):
    from mcp.client.stdio import stdio_client
    from tools.mcp import install_portable_mcp, manage_portable_mcp

    from mcp import ClientSession, StdioServerParameters

    base = tmp_path.resolve()
    home = base / "home"
    for skill in (MODEL, QUANTUM, KINETICS, ML, ORCHESTRATION):
        old = home / ".codex/skills" / skill / "SKILL.md"
        old.parent.mkdir(parents=True)
        old.write_text(f"---\nname: {skill}\ndescription: stale fixture\n---\n")
    manager = base / "manager"
    release = install_portable_mcp.install(base / "releases/local", managed=True)
    manage_portable_mcp.activate(manager, release, Path(sys.executable))
    assert codex_install.verify_install(manager)["status"] == "verified"

    async def run(kind, args, previous=None):
        project = base / kind
        project.mkdir()
        env = {
            "HOME": str(home), "CODEX_HOME": str(home / ".codex"),
            "CHEM_COMPUTE_TASK_AUTHORITY_DSN": "", "CHEM_COMPUTE_PROJECT_ROOT": str(project),
            "CHEM_COMPUTE_EVIDENCE_ROOT": str(base / "evidence"),
            "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1",
        }
        params = StdioServerParameters(command=sys.executable, args=["-I", *args], cwd=str(project), env=env)
        async with stdio_client(params) as streams, ClientSession(*streams) as session:
            return await _ordinary_project(session, project, kind, previous)

    source = asyncio.run(run("source", ["-c", SOURCE_ENTRY, str(helpers.ROOT)]))
    managed = asyncio.run(run("shared", [str(manager / "launch_active.py")], source["schema_version"]))
    assert source["version"] == managed["version"]
    assert source["files"] == managed["files"]
    record_property("ordinary_guides", json.dumps({"source": source, "managed": managed}))
