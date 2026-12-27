from __future__ import annotations

import errno
import hashlib
import importlib
import json
import os
import stat
import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest
from _mcp_router_helpers import load_chem_mcp_server

ROOT = Path(__file__).resolve().parents[3]
MANAGER_SCRIPT = ROOT / "tools" / "mcp" / "manage_portable_mcp.py"


@pytest.mark.skipif(os.name != "posix", reason="local managed release")
def test_managed_releases_share_skills_and_retire_only_when_idle(tmp_path):
    import time

    from tools.mcp import install_portable_mcp as installer
    from tools.mcp import manage_portable_mcp as manager

    home = tmp_path.resolve()
    root = home / "manager"
    python = Path(sys.executable)
    first = installer.install(home / "releases/first", managed=True)
    result = manager.activate(root, first, python)
    second = installer.install(home / "releases/second")
    for release in (first, second):
        manifest = json.loads((release / "install-manifest.json").read_bytes())
        assert Path(manifest["shared_skills_root"]) == ROOT / ".codex/skills"
        assert not (release / "skills").exists()
        assert not (release / "fixtures").exists()
        assert not (release / "requirements-extras").exists()
        assert not any(k.startswith("skills/") for k in manifest["files"])
    assert result["current"]["python"] == str(python)
    assert result["shared_skills_root"] == str(ROOT / ".codex/skills")
    child = subprocess.Popen(
        [sys.executable, "-c", "import sys; sys.stdin.read()"], cwd=first, stdin=subprocess.PIPE
    )
    try:
        result = manager.activate(root, second, python)
        assert not result.get("previous")
        assert first.exists() and second.exists()
        assert manager.activate(root, second, python)["current"] == result["current"]
        with pytest.raises(manager.ManagerFailure, match="previous_release_missing"):
            manager.rollback(root)
    finally:
        child.communicate(timeout=10)
    for _ in range(150):
        state = json.loads((root / "active-release.json").read_bytes())
        if not first.exists() and not state.get("retiring"):
            break
        time.sleep(0.1)
    assert not first.exists() and second.exists()
    assert not state.get("retiring")
    with pytest.raises(ValueError, match="requires_manager"):
        installer.install_overwrite(second)


@pytest.mark.skipif(os.name != "posix", reason="local managed release")
def test_retirement_checks_identity_runtime_and_user_edits(tmp_path, monkeypatch):
    import py_compile
    import sqlite3
    from contextlib import closing

    from tools.mcp import install_portable_mcp as installer
    from tools.mcp import manage_portable_mcp as manager

    monkeypatch.setattr(manager, "_start_retirement", lambda *_: None)
    home = tmp_path.resolve()
    root = home / "manager"
    first = installer.install(home / "releases/first", managed=True)
    binding = manager.activate(root, first, Path(sys.executable))["current"]
    second = installer.install(home / "releases/second")
    manager.activate(root, second, Path(sys.executable))
    with pytest.raises(ValueError, match="identity_changed"):
        manager._verify_retiring_release(first, {**binding, "release_id": "different"})
    with closing(sqlite3.connect(first.parent / ".first.runtime-lock.sqlite3")) as db:
        db.execute("BEGIN")
        db.execute("SELECT id FROM release_guard").fetchone()
        with pytest.raises(sqlite3.OperationalError, match="locked"):
            manager._retire_one(root, binding)
    note = first / "results.txt"
    note.write_text("keep")
    with pytest.raises(ValueError, match="unmanaged_release_entry"):
        manager._retire_one(root, binding)
    assert note.read_text() == "keep"
    note.unlink()
    program = first / "launch.py"
    data = program.read_bytes()
    program.write_bytes(b"!" + data[1:])
    with pytest.raises(ValueError, match="modified_release_file"):
        manager._retire_one(root, binding)
    program.write_bytes(data)
    py_compile.compile(str(program), doraise=True)
    if sys.platform == "darwin":
        import struct

        finder = first / ".DS_Store"
        finder.write_bytes(b"keep")
        with pytest.raises(ValueError, match="unmanaged_release_entry"):
            manager._retire_one(root, binding)
        assert finder.read_bytes() == b"keep"
        finder.write_bytes(struct.pack(">I4sIII", 1, b"Bud1", 4096, 2048, 4096) + bytes(6128))
    manager._retire_one(root, binding)
    assert not first.exists() and second.exists()


def _manager_cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(MANAGER_SCRIPT), *args],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )


def test_immutable_activation_and_rollback_reverify_each_release(tmp_path):
    load_chem_mcp_server()
    installer = importlib.import_module("install_portable_mcp")
    manager = importlib.import_module("manage_portable_mcp")
    first = installer.install(tmp_path / "first")
    knowledge = first / "skills/chem-knowledge/assets/chemexpert-73"
    assert (knowledge / "search.py").is_file()
    assert not list(knowledge.glob("*.json"))
    assert not list((knowledge / "integration").glob("*.sqlite3*"))
    assert not (knowledge / "handbook.html").exists()
    second = installer.install(tmp_path / "second")
    root = tmp_path / "manager"
    manager.activate(root, first, Path(sys.executable))
    manager.activate(root, second, Path(sys.executable))
    assert json.loads((root / "active-release.json").read_text())["current"]["release"] == str(
        second
    )
    manager.rollback(root)
    assert json.loads((root / "active-release.json").read_text())["current"]["release"] == str(
        first
    )
    (second / "launch.py").write_text("tamper")
    with pytest.raises(ValueError, match="verification_failed"):
        manager.activate(root, second, Path(sys.executable))
    assert json.loads((root / "active-release.json").read_text())["current"]["release"] == str(
        first
    )


def test_windows_activation_upgrades_original_launcher_and_preserves_arguments(monkeypatch, tmp_path):
    load_chem_mcp_server()
    manager = importlib.import_module("manage_portable_mcp")
    root = tmp_path / "manager"
    release = tmp_path / "release with spaces"
    release.mkdir()
    (release / "launch.py").write_text(
        "import json, sys\n"
        "print(json.dumps(sys.argv[1:]))\n"
        "raise SystemExit(17)\n",
        encoding="utf-8",
    )
    manager_os = Mock(wraps=manager.os)
    manager_os.name = "posix"
    monkeypatch.setattr(manager, "os", manager_os)
    monkeypatch.setattr(
        manager, "diagnose", lambda release, python: {"status": "ok", "release": str(release)}
    )
    manager.activate(root, release, Path(sys.executable))
    launcher = root / "launch_active.py"
    legacy_source = launcher.read_text(encoding="utf-8")

    manager_os.name = "nt"
    result = manager.activate(root, release, Path(sys.executable))
    assert launcher.read_text(encoding="utf-8") != legacy_source
    assert result["previous"] is None
    arguments = ["project with spaces", 'quote " and backslash \\']
    launch = subprocess.run(
        [sys.executable, "-I", str(launcher), *arguments],
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    assert launch.returncode == 17, launch.stderr
    assert json.loads(launch.stdout) == arguments
    pointer = root / "active-release.json"
    state = json.loads(pointer.read_bytes())
    missing = root / "missing Python" / "python.exe"
    state["current"]["python"] = str(missing)
    pointer.write_text(json.dumps(state), encoding="utf-8")
    launch = subprocess.run(
        [sys.executable, "-I", str(launcher), "--runtime-probe"],
        capture_output=True, text=True, timeout=10, check=False,
    )
    assert launch.returncode == 2 and launch.stderr == ""
    diagnostic = json.loads(launch.stdout)
    assert diagnostic["error_code"] == "manager_active_interpreter_unavailable"
    assert Path(diagnostic["python"]) == missing


def test_manager_rejects_empty_manifest_without_executing_launcher(tmp_path):
    load_chem_mcp_server()
    manager = importlib.import_module("manage_portable_mcp")
    release = tmp_path / "bad"
    release.mkdir()
    (release / "install-manifest.json").write_text('{"files":{}}')
    (release / "launch.py").write_text("raise AssertionError('must not execute')")
    assert manager.diagnose(release, Path(sys.executable))["failures"] == ["invalid_file_manifest"]
    root = tmp_path / "manager"
    root.mkdir()
    (root / "active-release.json").symlink_to(tmp_path / "missing")
    with pytest.raises(ValueError, match="symlink"):
        manager.activate(root, release, Path(sys.executable))
    assert not (tmp_path / "missing").exists()


def test_activation_rename_failure_preserves_previous_pointer(monkeypatch, tmp_path):
    load_chem_mcp_server()
    manager = importlib.import_module("manage_portable_mcp")
    root = tmp_path / "manager"
    first, second = tmp_path / "first", tmp_path / "second"
    monkeypatch.setattr(
        manager, "diagnose", lambda release, python: {"status": "ok", "release": str(release)}
    )
    manager.activate(root, first, Path(sys.executable))
    state_path = root / "active-release.json"
    state = state_path.read_bytes()
    original_replace = manager.os.replace

    def fail_activation(source, target):
        if target == state_path:
            raise OSError("simulated failed active pointer rename")
        original_replace(source, target)

    with monkeypatch.context() as context:
        context.setattr(manager.os, "replace", fail_activation)
        with pytest.raises(OSError, match="failed active pointer rename"):
            manager.activate(root, second, Path(sys.executable))
    assert state_path.read_bytes() == state
    assert not list(root.glob(".activate-*"))
    assert manager.activate(root, second, Path(sys.executable))["previous"]["release"] == str(first)


def test_guarded_manager_reports_corrupt_path_and_release_id(tmp_path):
    load_chem_mcp_server()
    installer = importlib.import_module("install_portable_mcp")
    manager = importlib.import_module("manage_portable_mcp")
    release = installer.install(tmp_path / "guarded")
    python = Path(sys.executable)
    assert manager.diagnose(release, python)["status"] == "ok"

    relative = "skills/chem-real-compute-orchestration/SKILL.md"
    skill = release / relative
    before = skill.read_bytes()
    skill.write_bytes(b"!" + before[1:])
    corrupt = manager.diagnose(release, python)
    assert corrupt["error_code"] == "installed_file_integrity_failed"
    assert corrupt["affected_file"] == relative
    assert corrupt["manifest_integrity_verified"] and not corrupt["installed_integrity_verified"]
    skill.write_bytes(before)

    manifest_path = release / "install-manifest.json"
    manifest = json.loads(manifest_path.read_bytes())
    manifest["release_id"] = "0" * 32
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    mismatch = manager.diagnose(release, python)
    assert mismatch["error_code"] == "manifest_launcher_release_mismatch"
    assert not mismatch["installed_integrity_verified"] and mismatch["repair_hint"]


def test_manager_pins_manifest_revision_on_start_and_rollback(tmp_path):
    from tools import codex_install
    from tools.mcp import install_portable_mcp, manage_portable_mcp

    first = install_portable_mcp.install(tmp_path / "first")
    second = install_portable_mcp.install(tmp_path / "second")
    manager = tmp_path / "manager"
    python = Path(sys.executable)
    manage_portable_mcp.activate(manager, first, python)
    manifest = first / "install-manifest.json"
    original = manifest.read_bytes()
    changed = json.loads(original)
    changed["source_tree_dirty"] = not changed["source_tree_dirty"]
    manifest.write_text(json.dumps(changed), encoding="utf-8")
    assert codex_install.verify_install(first)["status"] == "verified"
    verified = codex_install.verify_install(manager)
    assert verified["error_code"] == "manager_release_manifest_mismatch"
    manage_portable_mcp.activate(manager, second, python)
    with pytest.raises(ValueError, match="rollback_release_identity_mismatch"):
        manage_portable_mcp.rollback(manager)
    manifest.write_bytes(original)
    assert manage_portable_mcp.rollback(manager)["current"]["release"] == str(first)


def test_manager_launch_rechecks_pinned_launcher_and_interpreter(tmp_path, monkeypatch):
    from tools import codex_install
    from tools.mcp import install_portable_mcp, manage_portable_mcp
    from tools.mcp.runtime_parity import probe_new_process

    release = install_portable_mcp.install(tmp_path / "发行")
    manager = tmp_path / "manager"
    python = Path(sys.executable)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PATH", str(python.parent) + os.pathsep + os.environ.get("PATH", ""))
    monkeypatch.setenv("CHEM_COMPUTE_EXPECTED_MANIFEST_SHA256", "inherited-invalid-digest")
    activated = manage_portable_mcp.activate(manager, release, Path(python.name))
    assert Path(activated["current"]["python"]) == python
    assert codex_install.verify_install(manager)["status"] == "verified"

    launcher = release / "launch.py"
    original = launcher.read_bytes()
    launcher.write_text("raise AssertionError('modified launcher ran')", encoding="utf-8")
    rejected = codex_install.verify_install(manager)
    assert rejected["error_code"] == "installed_file_integrity_failed"
    assert rejected["affected_file"] == "launch.py"
    launcher.write_bytes(original)

    pointer = manager / "active-release.json"
    state = pointer.read_bytes()
    broken = json.loads(state)
    broken["current"]["python"] = str(tmp_path / "missing-python")
    pointer.write_text(json.dumps(broken), encoding="utf-8")
    rejected = codex_install.verify_install(manager)
    assert rejected["error_code"] == "manager_active_interpreter_unavailable"
    probe = probe_new_process(manager, include_binding=True)
    assert probe["status"] == "error" and probe["error_code"] == rejected["error_code"]
    assert probe["python"] == broken["current"]["python"]
    pointer.write_bytes(state)
    assert codex_install.verify_install(manager)["status"] == "verified"
    assert probe_new_process(manager, include_binding=True)["active_binding_status"] == "confirmed"


def test_activation_cannot_publish_interpreter_missing_core_dependencies(tmp_path):
    from venv import EnvBuilder

    from tools.mcp import install_portable_mcp, manage_portable_mcp
    from tools.mcp.runtime_parity import probe_new_process

    manager = tmp_path / "管理 入口"
    release = install_portable_mcp.install(tmp_path / "发行 一")
    candidate = install_portable_mcp.install(tmp_path / "发行 二")
    manage_portable_mcp.activate(manager, release, Path(sys.executable))
    state = (manager / "active-release.json").read_bytes()
    environment = tmp_path / "no dependencies"
    EnvBuilder(with_pip=False, symlinks=os.name != "nt").create(environment)
    python = environment / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    probe = probe_new_process(candidate, str(python))
    assert probe["status"] == "error" and probe["error_code"] == "runtime_dependency_missing"
    assert probe["missing_dependency"] == "mcp" and Path(probe["python"]) == python
    assert probe["installed_integrity_verified"] and not probe["runtime_imports_verified"]
    with pytest.raises(manage_portable_mcp.ManagerFailure) as error:
        manage_portable_mcp.activate(manager, candidate, python)
    assert error.value.fields["verification_error_code"] == "runtime_dependency_missing"
    assert error.value.fields["dependency"] == "mcp"
    assert (manager / "active-release.json").read_bytes() == state
    activated = manage_portable_mcp.activate(manager, candidate, Path(sys.executable))
    assert activated["previous"]["release"] == str(release)
    fresh = probe_new_process(manager, include_binding=True)
    assert fresh["active_binding_status"] == "confirmed"
    assert fresh["probed_release"] == activated["current"]


def test_activation_rejects_release_and_manager_links(tmp_path):
    from tools import codex_install
    from tools.mcp import install_portable_mcp
    from tools.mcp import manage_portable_mcp as manager

    release = install_portable_mcp.install(tmp_path / "release")
    root = tmp_path / "manager"
    python = Path(sys.executable)
    manager.activate(root, release, python)
    pointer = root / "active-release.json"
    before = pointer.read_bytes()
    with pytest.raises(ValueError, match="manager_root_inside_release"):
        manager.activate(release / "nested-manager", release, python)
    assert not (release / "nested-manager").exists()
    link = tmp_path / "release-link"
    try:
        link.symlink_to(release, target_is_directory=True)
    except OSError as error:
        pytest.skip(f"directory symlinks unavailable: {error}")
    assert manager.diagnose(link, python)["error_code"] == "release_unsafe_path"
    assert codex_install.verify_install(link)["error_code"] == "installed_launcher_unsafe"
    with pytest.raises(ValueError, match="release_verification_failed"):
        manager.activate(root, link, python)
    assert pointer.read_bytes() == before

    checkout_link = tmp_path / "source-link"
    checkout_link.symlink_to(ROOT, target_is_directory=True)
    with pytest.raises(ValueError, match="manager_root_must_be_outside_source_repository"):
        manager.activate(checkout_link / "temporary-manager", release, python)
    assert not (ROOT / "temporary-manager").exists()


@pytest.mark.skipif(os.name != "posix", reason="POSIX directory fsync")
def test_activation_retries_after_storage_failure_before_and_after_publication(tmp_path, monkeypatch):
    from tools.mcp import manage_portable_mcp as manager

    root = tmp_path / "manager"
    first, second = tmp_path / "first", tmp_path / "second"
    monkeypatch.setattr(manager, "diagnose", lambda release, python: {
        "status": "ok", "release": str(release),
    })
    python = Path(sys.executable)
    manager.activate(root, first, python)
    pointer = root / "active-release.json"
    before = pointer.read_bytes()
    real_sync = os.fsync

    def fail_sync(directory):
        def inject(fd):
            if stat.S_ISDIR(os.fstat(fd).st_mode) == directory:
                raise OSError(errno.ENOSPC, "simulated storage failure")
            return real_sync(fd)
        return inject

    with monkeypatch.context() as context:
        context.setattr(os, "fsync", fail_sync(False))
        with pytest.raises(OSError, match="simulated storage failure"):
            manager.activate(root, second, python)
    assert pointer.read_bytes() == before

    with monkeypatch.context() as context:
        context.setattr(os, "fsync", fail_sync(True))
        with pytest.raises(ValueError, match="publication_sync_failed"):
            manager.activate(root, second, python)
    assert json.loads(pointer.read_bytes())["current"]["release"] == str(second)
    assert manager.activate(root, second, python)["previous"]["release"] == str(first)


def test_manager_cli_returns_json_for_missing_release_without_traceback(tmp_path):
    missing = tmp_path / "private-name" / "absent-release"
    result = _manager_cli("diagnose", "--release", str(missing))
    payload = json.loads(result.stdout)
    assert result.returncode == 2
    assert result.stderr == ""
    assert payload["schema_version"] == "chem.compute.portable_manager_error.v1"
    assert payload["status"] == "failed"
    assert payload["error_code"] == "release_not_found"
    assert payload["repair_hint"]
    assert payload["release_path_redacted"] is True
    assert str(tmp_path) not in result.stdout
    assert "Traceback" not in result.stdout


def test_manager_cli_classifies_corrupt_manifest_json(tmp_path):
    release = tmp_path / "release"
    release.mkdir()
    (release / "install-manifest.json").write_text("{bad json", encoding="utf-8")
    result = _manager_cli("diagnose", "--release", str(release))
    payload = json.loads(result.stdout)
    assert result.returncode == 2
    assert result.stderr == ""
    assert payload["status"] == "failed"
    assert payload["error_code"] == "manifest_invalid_json"
    assert payload["repair_hint"]
    assert "Traceback" not in result.stdout


@pytest.mark.parametrize(
    ("field", "error_code"),
    [
        ("source_commit", "manifest_source_commit_missing"),
        ("source_tree_dirty", "manifest_source_tree_dirty_missing"),
    ],
)
def test_manager_classifies_missing_provenance_fields(tmp_path, field, error_code):
    release = tmp_path / "release"
    release.mkdir()
    manifest = {
        "schema_version": "chem.compute.portable-install.v1",
        "source_commit": "abc",
        "source_tree_dirty": False,
        "files": {"launch.py": {"sha256": "unused"}},
    }
    del manifest[field]
    (release / "install-manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    result = _manager_cli("diagnose", "--release", str(release))
    payload = json.loads(result.stdout)
    assert result.returncode == 2
    assert result.stderr == ""
    assert payload["error_code"] == error_code
    assert payload["field"] == field


def test_manager_classifies_missing_and_unsupported_manifest_schema(tmp_path):
    release = tmp_path / "release"
    release.mkdir()
    path = release / "install-manifest.json"
    path.write_text(json.dumps({"files": {"launch.py": {}}}), encoding="utf-8")
    missing = _manager_cli("diagnose", "--release", str(release))
    assert json.loads(missing.stdout)["error_code"] == "manifest_schema_version_missing"
    path.write_text(
        json.dumps({"schema_version": "chem.compute.portable-install.v9"}), encoding="utf-8"
    )
    unsupported = _manager_cli("diagnose", "--release", str(release))
    assert json.loads(unsupported.stdout)["error_code"] == "manifest_schema_version_unsupported"


@pytest.mark.skipif(os.name != "posix", reason="local managed release")
def test_managed_activation_survives_retirement_launch_failure(tmp_path, monkeypatch, capsys):
    from tools.mcp import install_portable_mcp as installer
    from tools.mcp import manage_portable_mcp as manager

    home = tmp_path.resolve()
    root = home / "manager"
    first = installer.install(home / "releases/first", managed=True)
    previous = manager.activate(root, first, Path(sys.executable))["current"]
    second = installer.install(home / "releases/second", managed=True)
    pointer = root / "active-release.json"

    def unavailable(*_):
        raise OSError(errno.EAGAIN, "cannot start cleanup")

    monkeypatch.setattr(manager, "_start_retirement", unavailable)
    capsys.readouterr()
    code = manager.main(["activate", "--manager-root", str(root), "--release", str(second)])
    result = json.loads(capsys.readouterr().out)
    state = json.loads(pointer.read_text())
    assert state["current"]["release"] == str(second) and state["retiring"] == [previous]
    assert code == 0 and result["status"] == "ok" and result["current"] == state["current"]
    assert result["retirement_status"] == "deferred" and result["repair_hint"]
    assert first.exists() and "retirement_status" not in state
    wait = []
    owners = iter([{first: {1234}}, {first: set()}, {first: set()}])
    monkeypatch.setattr(manager, "_holders", lambda _: next(owners))
    monkeypatch.setattr(manager, "_wait_for_exit", lambda pids: wait.append((pids, first.exists())))
    manager._retire_pending(root)
    assert wait == [({1234}, True)] and not first.exists() and second.exists()
    assert json.loads(pointer.read_text()) == {**state, "retiring": []}


@pytest.mark.skipif(os.name != "posix", reason="local managed release")
@pytest.mark.parametrize("key", ["current", "previous"])
def test_incomplete_binding_cannot_be_queued_for_retirement(tmp_path, monkeypatch, key):
    from tools.mcp import install_portable_mcp as installer
    from tools.mcp import manage_portable_mcp as manager

    home = tmp_path.resolve()
    root = home / "manager"
    root.mkdir()
    release = installer.install(home / "releases/second", managed=True)
    pointer = root / "active-release.json"
    before = json.dumps({key: {"release": str(home / "releases/first")}})
    pointer.write_text(before)
    monkeypatch.setattr(manager, "_start_retirement", lambda *_: pytest.fail("invalid queue"))
    with pytest.raises(manager.ManagerFailure, match="active_state_invalid_shape"):
        manager.activate(root, release, Path(sys.executable))
    assert pointer.read_text() == before


@pytest.mark.parametrize("broken", [None, {}, [None], ["path"], [{}], [{"release": []}]])
def test_damaged_retirement_queue_keeps_pointer_and_returns_json(tmp_path, broken, capsys):
    from tools.mcp import manage_portable_mcp as manager

    root = tmp_path.resolve() / "manager"
    root.mkdir()
    pointer = root / "active-release.json"
    before = json.dumps({"current": {"release": "/a", "python": "/b"}, "retiring": broken})
    pointer.write_text(before)
    assert manager.main(["rollback", "--manager-root", str(root)]) == 2
    result = json.loads(capsys.readouterr().out)
    assert result["error_code"] == "active_state_invalid_shape"
    assert pointer.read_text() == before


def test_manager_cli_classifies_rollback_missing_previous_and_bad_state(tmp_path):
    root = tmp_path / "manager"
    root.mkdir()
    state = root / "active-release.json"
    state.write_text(json.dumps({"current": {"release": "x", "python": "y"}}))
    missing_previous = _manager_cli("rollback", "--manager-root", str(root))
    payload = json.loads(missing_previous.stdout)
    assert missing_previous.returncode == 2
    assert missing_previous.stderr == ""
    assert payload["error_code"] == "previous_release_missing"

    state.write_text("not-json", encoding="utf-8")
    invalid_state = _manager_cli("rollback", "--manager-root", str(root))
    assert invalid_state.returncode == 2
    assert invalid_state.stderr == ""
    assert json.loads(invalid_state.stdout)["error_code"] == "active_state_invalid_json"


def test_manager_cli_classifies_activation_of_missing_release(tmp_path):
    root = tmp_path / "manager"
    missing = tmp_path / "missing-release"
    result = _manager_cli(
        "activate",
        "--manager-root",
        str(root),
        "--release",
        str(missing),
    )
    payload = json.loads(result.stdout)
    assert result.returncode == 2
    assert result.stderr == ""
    assert payload["error_code"] == "release_not_found"
    assert payload["verification_error_code"] == "release_not_found"


def _valid_manifest_release(path: Path) -> Path:
    path.mkdir()
    launcher = path / "launch.py"
    launcher.write_text("print('verified')\n", encoding="utf-8")
    (path / "install-manifest.json").write_text(
        json.dumps(
            {
                "schema_version": "chem.compute.portable-install.v1",
                "source_commit": None,
                "source_tree_dirty": None,
                "files": {
                    "launch.py": {
                        "sha256": hashlib.sha256(launcher.read_bytes()).hexdigest(),
                        "bytes": launcher.stat().st_size,
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    return path


def test_manager_cli_returns_json_for_verification_timeout(monkeypatch, tmp_path, capsys):
    load_chem_mcp_server()
    manager = importlib.import_module("manage_portable_mcp")
    release = _valid_manifest_release(tmp_path / "release")
    monkeypatch.setattr(
        manager.subprocess,
        "run",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            subprocess.TimeoutExpired(args[0], kwargs["timeout"])
        ),
    )
    code = manager.main(["diagnose", "--release", str(release)])
    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert code == 2
    assert captured.err == ""
    assert payload["error_code"] == "release_verification_timeout"
    assert payload["repair_hint"]


def test_manager_cli_returns_json_for_manifest_permission_error(monkeypatch, tmp_path, capsys):
    load_chem_mcp_server()
    manager = importlib.import_module("manage_portable_mcp")
    release = tmp_path / "release"
    release.mkdir()
    manifest_path = release / "install-manifest.json"
    original_read_bytes = Path.read_bytes

    def denied(path, *args, **kwargs):
        if path == manifest_path:
            raise PermissionError("sensitive directory path")
        return original_read_bytes(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_bytes", denied)
    code = manager.main(["diagnose", "--release", str(release)])
    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert code == 2
    assert captured.err == ""
    assert payload["error_code"] == "permission_denied"
    assert "sensitive directory path" not in captured.out
