from __future__ import annotations

import json
from pathlib import Path

from tools.mcp.runtime_parity import (
    compare_runtime_files,
    file_hashes,
    probe_new_process,
    runtime_content_sha256,
    session_transition,
)


def test_server_reclaims_only_owned_paths_after_exit(tmp_path, monkeypatch):
    import tempfile

    from _mcp_test_helpers import initialize_mcp, start_mcp_server

    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    evidence = tmp_path / "evidence"
    evidence.mkdir()
    marker = evidence / "retain"
    marker.touch()
    with start_mcp_server("remote-transfer", fixture_evidence_root=evidence) as process:
        try:
            initialize_mcp(process)
            assert list(tmp_path.glob("chem-mcp-project-*"))
            assert list(evidence.glob("chem-mcp-authority-*"))
        finally:
            process.terminate()
            process.communicate(timeout=10)
    assert list(evidence.iterdir()) == [marker]
    assert not list(tmp_path.glob("chem-mcp-project-*"))


def test_source_coverage_preserves_completed_calls_before_forced_exit(tmp_path, monkeypatch):
    import ast

    from _mcp_test_helpers import ROOT, call_mcp_tool, initialize_mcp, start_mcp_server
    from coverage import CoverageData

    monkeypatch.delenv("CHEM_COMPUTE_TEST_PORTABLE_ROOT", raising=False)
    monkeypatch.setenv("CHEM_COMPUTE_TEST_MCP_COVERAGE_DIR", str(tmp_path))
    (tmp_path / "phonopy.yaml").write_text("frequency: -0.2\nfrequency: 1.3\n")
    (tmp_path / "wannier90.win").write_text("num_wann = 4\n")
    (tmp_path / "wannier90.wout").write_text("Total spread 10.5\n")
    process = start_mcp_server("electronic-post")
    try:
        initialize_mcp(process)
        args = {"workdir": str(tmp_path)}
        first = call_mcp_tool(process, "phonopy_run_and_parse", dict(args, parse_only=True), 1)
        second = call_mcp_tool(process, "wannier90_postprocess_check", args, 2)
    finally:
        process.kill()
        process.wait()
    assert first["summary"]["imaginary_mode_count"] == 1
    assert second["summary"]["total_spread"] == 10.5
    shard, = tmp_path.glob(".coverage.*")
    data = CoverageData(basename=str(shard))
    data.read()
    source = ROOT / "tools/mcp/servers/electronic_post.py"
    hits = set(data.lines(str(source)) or ())
    functions = {node.name: node for node in ast.parse(source.read_bytes()).body
                 if isinstance(node, ast.FunctionDef)}
    for name in ("parse_phonopy_summary", "parse_wannier_summary"):
        assert functions[name].body[0].lineno in hits


def test_source_has_one_unified_mcp_wrapper() -> None:
    wrapper_root = Path(__file__).parents[3] / "tools" / "mcp" / "wrappers"
    wrapper_names = {
        path.stem.removeprefix("chem-").removesuffix("-mcp")
        for path in wrapper_root.glob("chem-*-mcp.ps1")
    }
    assert wrapper_names == {"compute"}


def test_server_version_includes_source_commit(monkeypatch) -> None:
    root = Path(__file__).parents[3]
    monkeypatch.syspath_prepend(str(root / "tools" / "mcp"))
    from chem_mcp_server import runtime_server_version

    monkeypatch.setenv("CHEM_COMPUTE_SOURCE_COMMIT", "abcdef0123456789")
    assert runtime_server_version() == "0.1.0+abcdef012345"


def test_server_version_falls_back_to_runtime_bytes(monkeypatch) -> None:
    root = Path(__file__).parents[3]
    monkeypatch.syspath_prepend(str(root / "tools" / "mcp"))
    from chem_mcp_server import runtime_server_version

    monkeypatch.delenv("CHEM_COMPUTE_SOURCE_COMMIT", raising=False)
    assert runtime_server_version().startswith("0.1.0+sha256.")


def test_runtime_parity_detects_missing_and_changed_files(tmp_path: Path) -> None:
    source = tmp_path / "source"
    installed = tmp_path / "installed"
    source.mkdir()
    installed.mkdir()
    (source / "chem_mcp_server.py").write_text("source\n", encoding="utf-8")
    (source / "runtime_probe.py").write_text("probe\n", encoding="utf-8")
    (installed / "chem_mcp_server.py").write_text("installed\n", encoding="utf-8")
    report = compare_runtime_files(source, installed)
    assert report["status"] == "drift"
    assert report["drifted"] == ["chem_mcp_server.py"]
    assert report["missing"] == ["runtime_probe.py"]


def test_runtime_parity_matches_identical_file_trees(tmp_path: Path) -> None:
    source = tmp_path / "source"
    installed = tmp_path / "installed"
    source.mkdir()
    installed.mkdir()
    (source / "runtime_probe.py").write_bytes(b"probe\n")
    (installed / "runtime_probe.py").write_bytes(b"probe\n")
    assert file_hashes(source) == file_hashes(installed)
    assert compare_runtime_files(source, installed)["status"] == "match"


def test_managed_parity_keeps_strict_integrity_and_does_not_hide_missing_code(tmp_path):
    from tools.mcp import install_portable_mcp as installer

    source = Path(__file__).parents[3] / "tools/mcp"
    release = installer.install(tmp_path / "releases/local", managed=True)
    installed = release / "tools/mcp"
    probe = probe_new_process(release, include_origin=True, include_binding=True)
    assert probe["status"] == "ok"
    assert probe["managed_release"] is True
    assert probe["runtime_content_sha256"] == runtime_content_sha256(source, source.parents[1] / "packages")
    assert probe["runtime_content_sha256"] == runtime_content_sha256(installed, release / "packages")
    assert compare_runtime_files(source, installed)["status"] == "drift"
    report = compare_runtime_files(source, installed, managed=True)
    assert report["status"] == "match"
    assert "install_portable_mcp.py" in report["packaging_only"]
    assert report["source_sha256"] == report["installed_sha256"]
    assert not (installed / "portable-extras").exists()

    # Only a specific top-level packaging path is optional. A handler with
    # the same basename, or a changed deployed manager, must still fail.
    (installed / "servers" / "install_portable_mcp.py").write_bytes(b"unexpected")
    (installed / "mcp_catalog.py").unlink()
    (release / "manage.py").write_bytes(b"changed")
    (installed / "manage_portable_mcp.py").write_bytes((source / "manage_portable_mcp.py").read_bytes())
    (release / "requirements.in").unlink()
    (release / "requirements.txt").write_bytes(b"changed")
    changed = compare_runtime_files(source, installed, managed=True)
    assert changed["status"] == "drift"
    assert changed["unexpected"] == ["manage_portable_mcp.py", "servers/install_portable_mcp.py"]
    assert changed["missing"] == ["mcp_catalog.py", "portable-requirements.in"]
    assert changed["drifted"] == ["manage_portable_mcp.py", "portable-requirements.lock"]
    assert probe_new_process(release)["status"] == "error"


def test_runtime_identity_includes_extracted_handlers_and_engine_sources(tmp_path: Path) -> None:
    runtime = tmp_path / "tools" / "mcp"
    source = tmp_path / "packages" / "engine" / "src"
    runtime.mkdir(parents=True)
    source.mkdir(parents=True)
    (runtime / "chem_mcp_server.py").write_text("# stable entry\n")
    handler = runtime / "mcp_catalog.py"
    handler.write_text("# first implementation\n")
    before = runtime_content_sha256(runtime, tmp_path / "packages")
    handler.write_text("# changed implementation\n")
    runtime_content_sha256.cache_clear()
    moved = runtime_content_sha256(runtime, tmp_path / "packages")
    assert moved != before
    (source / "parser.py").write_text("# changed parser\n")
    runtime_content_sha256.cache_clear()
    assert runtime_content_sha256(runtime, tmp_path / "packages") != moved


def test_probe_reports_pointer_change_instead_of_pairing_two_releases(tmp_path, monkeypatch):
    from subprocess import CompletedProcess

    manager = tmp_path / "manager 发行"
    manager.mkdir()
    launcher = manager / "launch_active.py"
    launcher.touch()
    state = manager / "active-release.json"
    opened = {
        "release": str(tmp_path / "release-a"), "python": str(tmp_path / "venv" / "python"),
        "release_id": "a", "manifest_sha256": "a" * 64,
    }

    def point_at(binding):
        state.write_text(json.dumps({"version": "chem.compute.active-release.v1", "current": binding}))

    point_at(opened)

    def completes_as_pointer_changes(command, **options):
        assert command[1:] == ["-I", str(launcher), "--runtime-probe"]
        assert options["env"]["CHEM_COMPUTE_RUNTIME_PROBE_BINDING"] == "1"
        point_at({**opened, "release_id": "b", "manifest_sha256": "b" * 64})
        return CompletedProcess(command, 0, json.dumps({
            "server_version": "0.1.0+release-a", "probed_release": opened,
        }))

    monkeypatch.setattr("tools.mcp.runtime_parity.subprocess.run", completes_as_pointer_changes)
    probe = probe_new_process(launcher, include_binding=True)
    assert probe["probed_release"] == opened
    assert probe["active_binding"]["release_id"] == "b"
    assert probe["active_binding_status"] == "changed_during_probe"
    assert session_transition("0.1.0+release-b", probe)["status"] == "retry_probe"
    assert session_transition("0.1.0+release-b", {"status": "error"})["status"] == "fresh_launch_unverified"
    assert session_transition("a", {"status": "ok", "server_version": "a"})["status"] == "same_runtime_version"


def test_probe_preserves_dependency_diagnostic_from_launcher(tmp_path, monkeypatch):
    from subprocess import CompletedProcess

    release = tmp_path / "release"
    release.mkdir()
    (release / "launch.py").write_text("launcher\n", encoding="utf-8")

    def missing_dependency(command, **options):
        return CompletedProcess(
            command,
            2,
            stdout=json.dumps({
                "status": "failed",
                "error_code": "runtime_dependency_missing",
                "missing_dependency": "psycopg_pool",
                "installed_integrity_verified": True,
            }),
            stderr="installation_integrity_failed: runtime_dependency_missing\n",
        )

    monkeypatch.setattr("tools.mcp.runtime_parity.subprocess.run", missing_dependency)
    result = probe_new_process(release)
    assert result["status"] == "error"
    assert result["error_code"] == "runtime_dependency_missing"
    assert result["missing_dependency"] == "psycopg_pool"
    assert result["installed_integrity_verified"] is True


def test_probe_resolves_relative_interpreter_before_changing_working_directory(tmp_path, monkeypatch):
    import os
    import sys

    from tools.mcp import install_portable_mcp

    release = install_portable_mcp.install(tmp_path / "中文 release")
    monkeypatch.chdir(tmp_path)
    if Path(sys.executable).drive != tmp_path.drive:
        import pytest

        pytest.skip("a relative interpreter path requires the same Windows drive")
    relative = os.path.relpath(sys.executable, tmp_path)
    response = probe_new_process(release, relative, include_binding=True)
    assert response["status"] == "ok", response
    assert Path(response["probed_release"]["python"]) == Path(sys.executable)


def test_smoke_refuses_checkout_output_before_creating_it(tmp_path, monkeypatch):
    import asyncio

    import pytest
    from tools import portable_install_smoke

    monkeypatch.setattr(portable_install_smoke, "ROOT", tmp_path)
    output = tmp_path / "new output"
    with pytest.raises(ValueError, match="smoke_destination_must_be_outside_source_repository"):
        asyncio.run(portable_install_smoke.smoke(output))
    assert not output.exists()
