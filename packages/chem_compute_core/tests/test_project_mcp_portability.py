from __future__ import annotations

import errno
import hashlib
import importlib
import json
import os
import subprocess
import sys
from pathlib import Path
from threading import Timer
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools" / "mcp"))
from _mcp_test_helpers import initialize_mcp, start_mcp_server  # noqa: E402


def test_runtime_does_not_require_developer_directory_markers(monkeypatch: Any) -> None:
    import chem_mcp_shared as shared

    monkeypatch.delenv("CHEM_COMPUTE_RUNTIME_ROOT", raising=False)
    monkeypatch.delenv("CHEM_COMPUTE_HOME", raising=False)
    monkeypatch.delenv("CHEM_COMPUTE_MAIN_PYTHON", raising=False)
    assert shared._local_runtime_root() == Path(sys.prefix).resolve()


@pytest.mark.parametrize(
    "platform, expected", [("nt", "Scripts/python.exe"), ("posix", "bin/python")]
)
def test_optional_environment_python_layout(platform: str, expected: str) -> None:
    import chem_mcp_shared as shared

    assert (
        shared.environment_python(Path("optional"), platform=platform)
        == Path("optional") / expected
    )


@pytest.mark.parametrize("explicit", [True, False])
def test_source_and_install_roots_are_never_projects(
    monkeypatch: Any, tmp_path: Path, explicit: bool
) -> None:
    from servers import authorization

    install = tmp_path / "installed"
    child = install / "child"
    child.mkdir(parents=True)
    monkeypatch.setenv("CHEM_COMPUTE_INSTALL_ROOT", str(install))
    monkeypatch.delenv("CHEM_COMPUTE_PROJECT_ROOT", raising=False)
    monkeypatch.chdir(child)
    for path in (ROOT, child):
        if not explicit:
            monkeypatch.chdir(path)
        with pytest.raises(authorization.AuthorizationTicketRootPolicyError):
            authorization.resolve_project_root(str(path) if explicit else None)


def test_missing_remote_configuration_refuses_target_and_root(monkeypatch: Any) -> None:
    import chem_mcp_shared as shared

    monkeypatch.setattr(shared, "REMOTE_DEFAULT_TARGET", "")
    monkeypatch.setattr(shared, "REMOTE_TARGET_ALIASES", {"default": ""})
    with pytest.raises(ValueError, match="CHEM_REMOTE_SSH_TARGET"):
        shared.normalize_remote_target(None)
    with pytest.raises(ValueError, match="CHEM_REMOTE_SSH_TARGET"):
        shared.normalize_remote_target("default")
    assert shared.normalize_remote_target("explicit-host") == "explicit-host"
    assert shared.remote_read_path_blocker("/anything", remote_root="") is not None


def clean_environment() -> dict[str, str]:
    return {key: value for key, value in os.environ.items() if not key.startswith("CHEM_")}


def test_command_override_is_explicit_and_invalid_override_is_reported(monkeypatch: Any) -> None:
    import chem_mcp_server as router
    import chem_mcp_shared as shared

    monkeypatch.setenv("CHEM_COMPUTE_COMMAND_SSH", "/explicit/ssh")
    monkeypatch.setattr(
        shared.shutil, "which", lambda value: value if value == "/explicit/ssh" else None
    )
    assert router.local_command_path("ssh") == shared.local_command_path("ssh") == "/explicit/ssh"
    monkeypatch.setenv("CHEM_COMPUTE_COMMAND_SSH", "/missing/ssh")
    with pytest.raises(ValueError, match="configured_command_not_found"):
        shared.local_command_path("ssh")


def test_installer_rejects_existing_and_source_destinations(tmp_path: Path) -> None:
    installer = importlib.import_module("install_portable_mcp")
    with pytest.raises(ValueError, match="must_be_new"):
        installer.install(tmp_path)
    with pytest.raises(ValueError, match="outside_source"):
        installer.install(ROOT / "must-not-create-portable-install")


def test_installer_keeps_current_launcher_available_while_copying_update(tmp_path, monkeypatch):
    installer = importlib.import_module("install_portable_mcp")
    root = tmp_path / "portable installation"
    root.mkdir()
    (root / "install-manifest.json").write_text("{}")
    (root / "launch.py").write_text("old launcher")

    def interrupted_copy(_staged_root, _launch_root):
        assert (root / "launch.py").read_text() == "old launcher"
        raise OSError("copy interrupted")

    monkeypatch.setattr(installer, "_write_snapshot", interrupted_copy)
    with pytest.raises(OSError, match="copy interrupted"):
        installer.install_overwrite(root)
    assert (root / "launch.py").read_text() == "old launcher"


def test_install_retries_after_disk_full_without_publishing_partial_copy(tmp_path, monkeypatch):
    installer = importlib.import_module("install_portable_mcp")
    root = tmp_path / "试验 install"
    real_write = installer._write_snapshot

    def interrupted_copy(staged, _launch_root, *, managed=False):
        staged.mkdir()
        (staged / "partial").touch()
        raise OSError(errno.ENOSPC, "simulated disk full")

    with monkeypatch.context() as context:
        context.setattr(installer, "_write_snapshot", interrupted_copy)
        with pytest.raises(OSError, match="disk full"):
            installer.install(root)
        assert not root.exists() and not list(tmp_path.glob(".*.stage-*"))
    assert installer._write_snapshot is real_write
    assert installer.install(root) == root.resolve()
    assert (root / "launch.py").is_file()


def test_overwrite_preserves_local_config_and_recovers_swap_failures(tmp_path, monkeypatch):
    installer = importlib.import_module("install_portable_mcp")
    root = installer.install(tmp_path / "覆盖 更新")
    launcher = root / "launch.py"
    original = launcher.read_bytes()
    config = root / "mcp-config.json"
    config.write_text('{"mcpServers": {}}\n', encoding="utf-8")
    config.chmod(0o444)
    user_file = root / "user-data.txt"
    user_file.write_text("must stay")
    with pytest.raises(ValueError, match=r"install_root_unmanaged_resource:user-data\.txt"):
        installer.install_overwrite(root)
    assert user_file.read_text() == "must stay" and launcher.read_bytes() == original
    user_file.unlink()

    real_write = installer._write_snapshot

    def corrupted_candidate(staged, launch_root):
        real_write(staged, launch_root)
        path = staged / "tools" / "mcp" / "mcp_identity.py"
        before = path.read_bytes()
        path.write_bytes(b" " + before[1:])  # keep the length identical

    with monkeypatch.context() as context:
        context.setattr(installer, "_write_snapshot", corrupted_candidate)
        with pytest.raises(ValueError, match="portable_candidate_integrity_failed"):
            installer.install_overwrite(root)
    assert launcher.read_bytes() == original

    original_replace = os.replace

    def failed_rename(source, target):
        if source.name == "install":
            raise OSError("injected publication failure")
        original_replace(source, target)

    with monkeypatch.context() as context:
        context.setattr(installer.os, "replace", failed_rename)
        with pytest.raises(OSError, match="injected publication failure"):
            installer.install_overwrite(root)
    assert launcher.read_bytes() == original
    assert not list(tmp_path.glob(".*.backup-*"))
    try:
        installer.install_overwrite(root)
        assert config.read_text() == '{"mcpServers": {}}\n'
        assert config.stat().st_mode & 0o200 == 0
    finally:
        config.chmod(0o644)


def test_managed_installer_lock_rejects_another_process_and_allows_retry(tmp_path):
    installer = importlib.import_module("install_portable_mcp")
    target = tmp_path / "concurrent install"
    command = [sys.executable, str(ROOT / "tools/mcp/install_portable_mcp.py"),
               "--install-root", str(target)]
    with installer._install_lock(target):
        result = subprocess.run(command, capture_output=True, text=True, timeout=15)
        assert result.returncode != 0 and "install_in_progress" in result.stderr
        assert not target.exists()
    completed = subprocess.run(command, capture_output=True, text=True, timeout=15, check=True)
    assert Path(json.loads(completed.stdout)["install_root"]) == target.resolve()


def test_launcher_rejects_unlisted_modules_and_package_roots(tmp_path):
    installer = importlib.import_module("install_portable_mcp")
    root = installer.install(tmp_path / "inventory")
    command = [sys.executable, "-I", str(root / "launch.py"), "--verify-install"]

    def error(code, relative):
        result = subprocess.run(command, capture_output=True, text=True, timeout=15)
        assert result.returncode == 2, result.stderr
        payload = json.loads(result.stdout)
        assert payload["error_code"] == code and payload["affected_file"] == relative

    shadow_module = root / "yaml.py"
    shadow_module.touch()
    error("installed_file_not_in_manifest", "yaml.py")
    shadow_module.unlink()
    (root / "packages/extra/src").mkdir(parents=True)
    error("installed_package_not_in_manifest", "packages/extra/src")
    (root / "packages/extra/src").rmdir()
    required = root / "skills/chem-real-compute-orchestration/references/methods.md"
    required.unlink()
    error("installed_file_integrity_failed", required.relative_to(root).as_posix())


def test_generated_bytecode_with_matching_source_does_not_break_installed_launch(tmp_path, monkeypatch):
    import importlib.util
    import marshal

    from _mcp_test_helpers import call_mcp_tool

    installer = importlib.import_module("install_portable_mcp")
    root = installer.install(tmp_path / "bytecode")
    source = root / "tools/mcp/chem_mcp_server.py"
    services = root / "tools/mcp/servers/services.py"
    more = [p for p in sorted(services.parent.glob("*.py")) if p != services][:11]
    subprocess.run(
        [
            sys.executable, "-I", "-c",
            "import py_compile,sys; [py_compile.compile(p, doraise=True) for p in sys.argv[1:]]",
            *map(str, [source, services, *more]),
        ],
        check=True,
        capture_output=True,
    )
    generated = list(source.parent.rglob("*.pyc"))
    assert len(generated) == 13
    verified = subprocess.run(
        [sys.executable, "-I", str(root / "launch.py"), "--verify-install"],
        capture_output=True, text=True, check=True,
    )
    result = json.loads(verified.stdout)
    assert result["installed_integrity_verified"] is True and result["ignored_generated_caches"] == 13

    cache_file = Path(importlib.util.cache_from_source(str(services)))
    edited = services.read_bytes().replace(b"Read project choices;", b"Only in generated cache;")
    assert edited != services.read_bytes()
    code = compile(edited, str(services), "exec")
    cache_file.write_bytes(cache_file.read_bytes()[:16] + marshal.dumps(code))
    monkeypatch.setenv("CHEM_COMPUTE_TEST_PORTABLE_ROOT", str(root))
    project = tmp_path / "project"
    process = start_mcp_server("compute", env_overrides={"CHEM_COMPUTE_PROJECT_ROOT": str(project)})
    try:
        initialize_mcp(process)
        details = call_mcp_tool(process, "chem_compute_list_tools", {
            "server": "services", "tool": "services_status", "detail": "full",
        })
        assert "Read project choices" in details["tools"][0]["description"]
    finally:
        process.terminate()
        process.communicate(timeout=10)

    orphan = source.parent / "__pycache__" / "not-deployed.cpython-312.pyc"
    orphan.write_bytes(generated[0].read_bytes())
    rejected = subprocess.run(
        [sys.executable, "-I", str(root / "launch.py"), "--verify-install"],
        capture_output=True, text=True, check=False,
    )
    assert json.loads(rejected.stdout)["affected_file"] == orphan.relative_to(root).as_posix()
    orphan.unlink()
    source.write_bytes(b"# tampered\n" + source.read_bytes())
    failed = subprocess.run(
        [sys.executable, "-I", str(root / "launch.py"), "--verify-install"],
        capture_output=True, text=True, check=False,
    )
    assert failed.returncode == 2
    assert json.loads(failed.stdout)["affected_file"] == "tools/mcp/chem_mcp_server.py"


def test_install_integrity_is_separate_from_dependency_and_readonly_checks(tmp_path):
    installer = importlib.import_module("install_portable_mcp")
    home = tmp_path / "isolated"
    home.mkdir()
    root = installer.install(home / "dependency check")
    launcher = root / "launch.py"
    asset = root / "requirements.txt"
    mode = asset.stat().st_mode
    asset.chmod(0o444)
    try:
        def verify(*args):
            result = subprocess.run(
                [sys.executable, "-I", "-S", str(launcher), *args],
                capture_output=True, text=True, timeout=15,
            )
            return result.returncode, json.loads(result.stdout)

        code, files = verify("--verify-files")
        assert code == 0 and files["installed_integrity_verified"]
        assert not files["runtime_imports_verified"]
        code, missing = verify("--verify-install")
        assert code == 2 and missing["installed_integrity_verified"]
        assert missing["error_code"] == "runtime_dependency_missing"
        assert missing["missing_dependency"] == "mcp"

        missing_pool = subprocess.run(
            [
                sys.executable,
                "-I",
                "-c",
                """
import runpy
import sys
from importlib.abc import MetaPathFinder

class MissingPool(MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.partition(".")[0] == "psycopg_pool":
            raise ModuleNotFoundError("fixture missing psycopg_pool", name=fullname)

sys.meta_path.insert(0, MissingPool())
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
""",
                str(launcher),
                "--runtime-probe",
            ],
            capture_output=True,
            text=True,
            timeout=15,
        )
        pool_reply = json.loads(missing_pool.stdout)
        assert missing_pool.returncode == 2
        assert pool_reply["error_code"] == "runtime_dependency_missing"
        assert pool_reply["missing_dependency"] == "psycopg_pool"
        assert pool_reply["installed_integrity_verified"] is True
        assert Path(pool_reply["python"]) == Path(sys.executable)
        restored = subprocess.run(
            [sys.executable, "-I", str(launcher), "--verify-install"],
            capture_output=True, text=True, timeout=15, check=True,
        )
        assert json.loads(restored.stdout)["runtime_imports_verified"] is True
    finally:
        asset.chmod(mode)


def test_install_recovers_from_interrupted_exchange_without_replacing_backup(tmp_path):
    installer = importlib.import_module("install_portable_mcp")
    root = installer.install(tmp_path / "replace")
    backup = root.with_name(".replace.backup-fixture")
    root.rename(backup)
    with pytest.raises(ValueError, match="install_recovery_required"):
        installer.install_overwrite(root)
    with pytest.raises(ValueError, match="install_recovery_required"):
        installer.install(root)
    assert not root.exists() and (backup / "launch.py").is_file()
    assert installer.recover_interrupted_install(root, backup) == root
    assert not backup.exists()
    assert installer.install_overwrite(root) == root


def test_recover_cli_targets_only_selected_backup(tmp_path):
    installer = importlib.import_module("install_portable_mcp")
    root = installer.install(tmp_path / "恢复 目标")
    backup = root.with_name(f".{root.name}.backup-known")
    unrelated = root.with_name(f".{root.name}.backup-user-resource")
    unrelated.mkdir()
    (unrelated / "notes.txt").write_text("keep")
    root.rename(backup)
    command = [sys.executable, "-I", str(ROOT / "tools/codex_install.py")]
    blocked = subprocess.run(
        [*command, "install", "--install-root", str(root), "--overwrite", "--json"],
        capture_output=True, text=True, timeout=15,
    )
    notice = json.loads(blocked.stdout)
    assert blocked.returncode == 2 and notice["error_code"] == "install_recovery_required"
    assert set(map(Path, notice["recovery_candidates"])) == {backup, unrelated}
    manifest = backup / "install-manifest.json"
    manifest_bytes = manifest.read_bytes()
    manifest.write_bytes(manifest_bytes[:-8])
    recover_command = [*command, "recover", "--install-root", str(root), "--backup", str(backup), "--json"]
    rejected = subprocess.run(recover_command, capture_output=True, text=True, timeout=15, check=False)
    assert rejected.returncode == 2
    failure = json.loads(rejected.stdout)
    assert failure["error_code"] == "install_recovery_backup_integrity_failed"
    assert failure["integrity_detail"] == "install-manifest.json"
    assert not root.exists() and (backup / "launch.py").is_file()
    manifest.write_bytes(manifest_bytes)
    restored = subprocess.run(
        recover_command,
        capture_output=True, text=True, timeout=15, check=True,
    )
    assert json.loads(restored.stdout)["status"] == "recovered"
    assert (root / "launch.py").is_file() and not backup.exists()
    assert (unrelated / "notes.txt").read_text() == "keep"


def test_published_install_remains_successful_when_backup_cleanup_fails(tmp_path, monkeypatch):
    from tools import codex_install

    root = Path(codex_install.install_project(tmp_path / "install")["install_root"])
    old_launcher = (root / "launch.py").read_bytes()
    monkeypatch.setattr(codex_install, "_load_installer", lambda _source: installer)
    installer = importlib.import_module("install_portable_mcp")
    original_rmtree = installer.shutil.rmtree

    def cleanup(path, **kwargs):
        if Path(path).name.startswith(".install.backup-"):
            raise PermissionError("fixture: backup locked")
        original_rmtree(path, **kwargs)

    with monkeypatch.context() as context:
        context.setattr(installer.shutil, "rmtree", cleanup)
        result = codex_install.install_project(root, overwrite=True)
    assert result["status"] == "installed"
    assert (root / "launch.py").read_bytes() != old_launcher
    [retained] = result["retained_backup_paths"]
    assert (Path(retained) / "launch.py").read_bytes() == old_launcher


@pytest.mark.parametrize("phase", ["staging", "renamed_old", "published_new"])
def test_killed_writer_leaves_only_complete_releases(tmp_path, phase):
    installer = importlib.import_module("install_portable_mcp")
    root = installer.install(tmp_path / "断点 更新")
    old_launcher = (root / "launch.py").read_bytes()
    config = root / "mcp-config.json"
    config.write_text('{"custom": true}', encoding="utf-8")
    driver = r"""
import os, sys
from pathlib import Path
from install_portable_mcp import install_overwrite
root, phase = Path(sys.argv[2]), sys.argv[3]
replace = os.replace
def pause():
    print("ready", flush=True)
    sys.stdin.readline()
def failpoint(source, target):
    if source == root and phase == "staging":
        pause()
    replace(source, target)
    if (source == root and phase == "renamed_old") or (target == root and phase == "published_new"):
        pause()
os.replace = failpoint
install_overwrite(root)
"""
    driver = "import sys; sys.path.insert(0,sys.argv[1]);\n" + driver
    with subprocess.Popen(
        [sys.executable, "-I", "-c", driver, str(ROOT / "tools/mcp"), str(root), phase],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    ) as writer:
        timer = Timer(30, writer.kill)
        timer.start()
        try:
            assert writer.stdout.readline().strip() == "ready"
        finally:
            timer.cancel()
            writer.kill()
            writer.communicate(timeout=10)

    candidates = installer.recovery_candidates(root)
    if phase == "renamed_old":
        assert not root.exists() and len(candidates) == 1
        with pytest.raises(ValueError, match="install_recovery_required"):
            installer.install_overwrite(root)
        assert installer.recover_interrupted_install(root, candidates[0]) == root
        assert not installer.recovery_candidates(root)
    else:
        assert root.is_dir()
        if phase == "published_new":
            assert candidates[0].joinpath("launch.py").read_bytes() == old_launcher
            with pytest.raises(ValueError, match="install_recovery_root_occupied"):
                installer.recover_interrupted_install(root, candidates[0])
    assert config.read_text(encoding="utf-8") == '{"custom": true}'
    assert ((root / "launch.py").read_bytes() == old_launcher) == (phase != "published_new")
    subprocess.run(
        [sys.executable, "-I", str(root / "launch.py"), "--verify-install"], check=True,
        capture_output=True, timeout=15,
    )
    installer.install_overwrite(root)
    assert installer.recovery_candidates(root) == (candidates if phase == "published_new" else [])


def test_install_discards_source_link_instead_of_copying_external_data(tmp_path, monkeypatch):
    installer = importlib.import_module("install_portable_mcp")
    source = tmp_path / "source"
    source.mkdir()
    external = tmp_path / "outside.txt"
    external.write_text("user data")
    try:
        (source / "linked.txt").symlink_to(external)
    except OSError:
        pytest.skip("filesystem cannot create symlinks")
    monkeypatch.setattr(installer, "SOURCE_ROOT", source)
    selected = tmp_path / "selected"
    with pytest.raises(ValueError, match=r"portable_source_unsafe:linked\.txt"):
        installer._copy_tree(source, selected)
    assert not selected.exists() and external.read_text() == "user data"


def test_installed_chon_replays_descriptor_training_after_restart(tmp_path):
    import asyncio

    from mcp.client.stdio import stdio_client
    from test_electronic_adsorption import inputs

    from mcp import ClientSession, StdioServerParameters

    pytest.importorskip("sklearn")
    installer = importlib.import_module("install_portable_mcp")
    snapshot = installer.install(tmp_path / "已安装 CHON")
    project, evidence = tmp_path / "project", tmp_path / "evidence"
    project.mkdir()
    evidence.mkdir()
    env = clean_environment()
    env.pop("PYTHONPATH", None)
    env.update(CHEM_COMPUTE_PROJECT_ROOT=str(project), CHEM_COMPUTE_EVIDENCE_ROOT=str(evidence))
    params = StdioServerParameters(
        command=sys.executable, args=["-I", str(snapshot / "launch.py")], env=env, cwd=str(project)
    )
    producer, consumer = "sumo_band_dos_render", "ml_train_evaluate_predictions"

    async def invoke(session, server, tool, arguments):
        reply = await session.call_tool(
            "chem_compute_call_tool", dict(server=server, tool=tool, arguments=arguments)
        )
        assert not reply.isError
        assert len(reply.content) == 1 and reply.content[0].type == "text"
        payload = reply.structuredContent
        assert json.loads(reply.content[0].text) == payload
        assert payload["handler_executed"], payload
        return payload["result"]

    async def exercise():
        retained = {}
        training_request = None
        async with stdio_client(params) as streams, ClientSession(*streams) as session:
            await session.initialize()
            domains = await session.call_tool("chem_compute_list_servers", {})
            assert {"electronic-post", "ml-train"} <= set(domains.structuredContent["servers"])
            discovery = await session.call_tool(
                "chem_compute_list_tools",
                {"selections": {"electronic-post": [producer], "ml-train": [consumer]}, "detail": "full"},
            )
            assert {row["canonical_name"] for row in discovery.structuredContent["tools"]} == {
                producer, consumer
            }
            for element in "CHON":
                folder = project / element
                folder.mkdir()
                request = inputs(folder, element)
                data = await invoke(session, "electronic-post", producer, request)
                study = data["adsorption_study"]
                assert [row["delta_e_ev"] for row in study["observations"]] == [-1, -2, -3, -4]
                matrix, dataset = data["feature_matrix"], data["dataset"]
                training = {
                    "operation": "matrix_regression_v1",
                    "feature_matrix": matrix,
                    "dataset": dataset,
                    "adsorption_study": study,
                    "folds": 2,
                    "seed": 3,
                    "trees": 8,
                    "export_model": True,
                }
                outcome = await invoke(
                    session, "ml-train", consumer, {"project_root": str(project), "request": training}
                )
                receipt = outcome["receipt"]
                assert all(
                    fold["train_groups"] == fold["test_groups"] == 2 for fold in receipt["folds"]
                )
                retained[element] = (receipt, matrix, dataset)
                if element == "H":
                    training_request = training
                    # Reproduce the cross-group geometry collision that broke the earlier CHON test.
                    sample = request["dos_batch"]["samples"][1]
                    paths = request["dataset"]["files"]
                    position = folder / sample["evidence"]["structure"]["path"]
                    original_position = position.read_text(encoding="utf-8")
                    originals = []
                    try:
                        for ref in [sample, paths["2"]["energy"]["clean"]]:
                            output = folder / ref["path"]
                            before = output.read_bytes()
                            originals.append((ref, output, before, ref["source_sha256"]))
                            changed = before.replace(b"Co", b"Fe").replace(
                                b"<v>4 0 0</v><v>0 4 0</v>", b"<v>0 4 0</v><v>-4 0 0</v>"
                            )
                            output.write_bytes(changed)
                            ref["source_sha256"] = hashlib.sha256(changed).hexdigest()
                        position.write_text(
                            original_position.replace("Co", "Fe").replace(
                                "4 0 0\n0 4 0\n", "0 4 0\n-4 0 0\n"
                            ),
                            encoding="utf-8",
                        )
                        collision = await invoke(session, "electronic-post", producer, request)
                        changed_study = collision["adsorption_study"]
                        assert any(
                            "cross_group_same_adsorbed_geometry" in blocker
                            for blocker in changed_study["ml_handoff"]["blockers"]
                        )
                        refused = await invoke(session, "ml-train", consumer, {
                            "project_root": str(project),
                            "request": {**training, "adsorption_study": changed_study},
                        })
                        assert "receipt" not in refused
                    finally:
                        for ref, output, before, digest in originals:
                            output.write_bytes(before)
                            ref["source_sha256"] = digest
                        position.write_text(original_position, encoding="utf-8")
                    restored = await invoke(session, "electronic-post", producer, request)
                    assert restored["adsorption_study"] == study
                    source = request["dataset"]["files"]["1"]["energy"]
                    source["clean"] = request["dataset"]["files"]["2"]["energy"]["clean"]
                    broken = await invoke(session, "electronic-post", producer, request)
                    refused = await invoke(session, "ml-train", consumer, {
                        "project_root": str(project),
                        "request": {**training, "adsorption_study": broken["adsorption_study"]},
                    })
                    assert "receipt" not in refused
        async with stdio_client(params) as streams, ClientSession(*streams) as session:
            await session.initialize()
            for receipt, matrix, dataset in retained.values():
                replay = {
                    "operation": "predict_grouped_v1", "feature_matrix": matrix,
                    "dataset": dataset, "artifact": receipt["artifact"],
                    "expected_sha256": receipt["artifact_sha256"],
                }
                checked = await invoke(
                    session, "ml-train", consumer, {"project_root": str(project), "request": replay}
                )
                assert checked["receipt"]["predictions"] == receipt["export_check"]

        # Suppress only the optional dependency in a child process. Use the actual launcher.
        blocked_import = """
import runpy, sys
class MissingSklearn:
    def find_spec(self, name, path=None, target=None):
        if name == "sklearn" or name.startswith("sklearn."):
            raise ModuleNotFoundError("sklearn disabled for this test", name="sklearn")
sys.meta_path.insert(0, MissingSklearn())
sys.argv[:] = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
"""
        without_optional = params.model_copy(update={
            "args": ["-I", "-c", blocked_import, str(snapshot / "launch.py")],
        })
        async with stdio_client(without_optional) as streams, ClientSession(*streams) as session:
            await session.initialize()
            tools = await session.list_tools()
            assert "chem_compute_project_tasks" in {row.name for row in tools.tools}
            availability = await session.call_tool(
                "chem_compute_call_tool",
                {
                    "server": "ml-train",
                    "tool": consumer,
                    "arguments": {"project_root": str(project), "request": training_request},
                },
            )
            assert "sklearn" in json.dumps(availability.structuredContent)
            assert "receipt" not in (availability.structuredContent.get("result") or {})

    asyncio.run(exercise())


def test_portable_helper_resolves_manager_entry_and_creates_new_project(tmp_path, monkeypatch):
    from tools.mcp import manage_portable_mcp

    installer = importlib.import_module("install_portable_mcp")
    first = installer.install(tmp_path / "release one")
    second = installer.install(tmp_path / "release two")
    manager = tmp_path / "manager path"
    manage_portable_mcp.activate(manager, first, Path(sys.executable))
    manage_portable_mcp.activate(manager, second, Path(sys.executable))
    monkeypatch.setenv("CHEM_COMPUTE_TEST_PORTABLE_ROOT", str(manager))
    project = tmp_path / "another-project"
    process = start_mcp_server(
        "compute",
        env_overrides={
            "CHEM_COMPUTE_PROJECT_ROOT": str(project),
            "CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path / "evidence"),
        },
    )

    try:
        response = initialize_mcp(process)
        assert response["result"]["serverInfo"]["version"]
        assert project.is_dir()
    finally:
        process.terminate()
        process.wait(timeout=10)


def test_manager_releases_os_lock_after_process_death(tmp_path):
    from tools.mcp import manage_portable_mcp

    installer = importlib.import_module("install_portable_mcp")
    first = installer.install(tmp_path / "release")
    manager = tmp_path / "管理 manager"
    manage_portable_mcp.activate(manager, first, Path(sys.executable))
    second = installer.install(tmp_path / "second")
    driver = """
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from manage_portable_mcp import serialized_activation
@serialized_activation
def transition(root):
    print("locked", flush=True)
    sys.stdin.readline()
transition(Path(sys.argv[2]))
"""
    lock = manager / ".activation.lock"
    with subprocess.Popen(
        [sys.executable, "-I", "-c", driver, str(ROOT / "tools/mcp"), str(manager)],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    ) as owner:
        timer = Timer(15, owner.kill)
        timer.start()
        try:
            assert owner.stdout.readline().strip() == "locked"
            with pytest.raises(ValueError, match="activation_in_progress"):
                manage_portable_mcp.activate(manager, second, Path(sys.executable))
            with pytest.raises(ValueError, match="activation_in_progress"):
                manage_portable_mcp.rollback(manager)
        finally:
            timer.cancel()
            owner.kill()
            owner.communicate(timeout=10)
    assert lock.is_file()
    assert (manager / ".activation-lock" / "portable-manager-v2").is_file()
    result = manage_portable_mcp.activate(manager, second, Path(sys.executable))
    assert result["status"] == "ok"
    legacy = manager / ".activation-lock"
    assert not legacy.exists()
    legacy.mkdir()
    (legacy / "unrelated").write_text("keep")
    with pytest.raises(ValueError, match="activation_legacy_lock_present"):
        manage_portable_mcp.rollback(manager)
    assert (legacy / "unrelated").exists()


def test_registered_launch_migrates_while_old_process_keeps_lazy_modules(tmp_path, monkeypatch):
    from _mcp_test_helpers import call_mcp_tool, portable_test_binding
    from tools import codex_install
    from tools.mcp import manage_portable_mcp

    installer = importlib.import_module("install_portable_mcp")
    root = installer.install(tmp_path / "原注册 路径")
    registered = root / "launch.py"
    config = root / "mcp-config.json"
    config_bytes = config.read_bytes()
    relative = "tools/mcp/servers/services.py"
    services = root / relative
    old_domain = services.read_bytes().replace(b"Read project choices;", b"Read legacy choices;")
    services.write_bytes(old_domain)
    manifest = root / "install-manifest.json"
    receipt = json.loads(manifest.read_bytes())
    receipt["files"][relative] = {
        "sha256": hashlib.sha256(old_domain).hexdigest(), "bytes": len(old_domain),
    }
    manifest.write_text(json.dumps(receipt), encoding="utf-8")
    project = tmp_path / "project"
    env = {"CHEM_COMPUTE_PROJECT_ROOT": str(project), "CHEM_COMPUTE_EVIDENCE_ROOT": str(project)}
    monkeypatch.setenv("CHEM_COMPUTE_TEST_PORTABLE_ROOT", str(registered))

    def connect():
        process = start_mcp_server("compute", env_overrides=env)
        info = initialize_mcp(process)["result"]["serverInfo"]
        return process, info["version"]

    def domain(process):
        response = call_mcp_tool(process, "chem_compute_list_tools", {
            "server": "services", "tool": "services_status", "detail": "full",
        })
        return response["tools"][0]["description"]

    old, old_version = connect()
    processes = [old]
    try:
        # A separate interpreter writes the same kind of cache the old runtime left behind.
        subprocess.run(
            [sys.executable, "-I", "-c", "import py_compile,sys; py_compile.compile(sys.argv[1], doraise=True)", str(services)],
            check=True, capture_output=True,
        )
        generated = tuple(services.parent.rglob("*.pyc"))
        assert generated
        manager, releases = tmp_path / "独立 manager", tmp_path / "独立 releases"
        receipt = codex_install.migrate_install(root, manager, releases)
        assert receipt["status"] == "migrated", receipt
        assert codex_install.migrate_install(root, manager, releases)["status"] == "already_migrated"
        assert config.read_bytes() == config_bytes and generated[0].is_file()
        assert services.read_bytes() == old_domain
        assert "Read legacy choices" in domain(old)
        assert portable_test_binding() == (registered, releases / "current")

        new, new_version = connect()
        processes.append(new)
        assert new_version != old_version and "Read project choices" in domain(new)
        for item in (root, manager, releases / "current", releases / "previous"):
            verified = codex_install.verify_install(item)
            assert verified["status"] == "verified", verified
            assert codex_install.install_project(item, overwrite=True)["status"] == "failed"

        manage_portable_mcp.rollback(manager)
        restored, restored_version = connect()
        processes.append(restored)
        assert restored_version == old_version and "Read legacy choices" in domain(restored)
        assert "Read project choices" in domain(new)
        assert not list((releases / "previous").rglob("*.pyc"))

        pointer = manager / "active-release.json"
        rollback_bytes = pointer.read_bytes()
        state = json.loads(rollback_bytes)
        state["current"]["release_id"] = "f" * 32
        pointer.write_text(json.dumps(state), encoding="utf-8")
        mismatch = codex_install.verify_install(root)
        assert mismatch["error_code"] == "manager_launcher_release_mismatch"
        pointer.write_text("{", encoding="utf-8")
        assert codex_install.verify_install(manager)["error_code"] == "manager_active_binding_invalid"
        pointer.write_bytes(rollback_bytes)
        assert codex_install.verify_install(root)["status"] == "verified"
    finally:
        for process in processes:
            process.terminate()
            process.communicate(timeout=10)


def test_migration_resumes_after_redirect_publication_fails(tmp_path, monkeypatch):
    from tools import codex_install
    from tools.mcp import install_portable_mcp as installer

    root = installer.install(tmp_path / "注册入口")
    launch = root / "launch.py"
    before = launch.read_bytes()
    manager = tmp_path / "manager path"
    releases = tmp_path / "releases path"
    replace = os.replace

    def fail_publish(source, destination):
        if Path(destination) == launch:
            raise OSError(errno.ENOSPC, "registration publication interrupted")
        replace(source, destination)

    with monkeypatch.context() as context:
        context.setattr(os, "replace", fail_publish)
        failed = codex_install.migrate_install(root, manager, releases)
        assert failed["error_code"] == "insufficient_storage"
        assert "registration publication interrupted" in failed["error"]
    assert launch.read_bytes() == before
    checkpoint = releases / ".migration-ready.json"
    checkpoint_bytes = checkpoint.read_bytes()
    invalid = {**json.loads(checkpoint_bytes), "state": []}
    checkpoint.write_text(json.dumps(invalid), encoding="utf-8")
    with pytest.raises(ValueError, match="portable_migration_checkpoint_invalid"):
        installer.migrate_to_manager(root, manager, releases)
    checkpoint.write_bytes(checkpoint_bytes)
    pointer = manager / "active-release.json"
    pointer_bytes = pointer.read_bytes()
    state = json.loads(pointer_bytes)
    state["current"], state["previous"] = state["previous"], state["current"]
    pointer.write_text(json.dumps(state), encoding="utf-8")
    with pytest.raises(ValueError, match="portable_migration_binding_changed_before_publication"):
        installer.migrate_to_manager(root, manager, releases)
    assert launch.read_bytes() == before
    pointer.write_bytes(pointer_bytes)
    result = installer.migrate_to_manager(root, manager, releases)
    assert result["resumed"] and installer.registered_manager_launcher(launch) == manager / "launch_active.py"
    assert (manager / "active-release.json").read_bytes() == pointer_bytes


def test_installed_lazy_module_validates_current_source_bytes(tmp_path, monkeypatch):
    from _mcp_test_helpers import call_mcp_tool

    installer = importlib.import_module("install_portable_mcp")
    root = installer.install(tmp_path / "release")
    monkeypatch.setenv("CHEM_COMPUTE_TEST_PORTABLE_ROOT", str(root))
    project = tmp_path / "project"
    process = start_mcp_server("compute", env_overrides={"CHEM_COMPUTE_PROJECT_ROOT": str(project)})
    try:
        initialize_mcp(process)
        source = root / "tools/mcp/servers/services.py"
        original = source.read_bytes()
        changed = original.replace(b"Read project choices", b"Read unknown choices")
        assert len(changed) == len(original) and changed != original
        stamp = source.stat()
        source.write_bytes(changed)
        os.utime(source, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
        query = {"server": "services", "tool": "services_status", "detail": "full", "refresh": True}
        rejected = call_mcp_tool(process, "chem_compute_list_tools", query, 3)
        assert rejected["status"] != "ok" and not rejected["tools"]
        source.write_bytes(original)
        recovered = call_mcp_tool(process, "chem_compute_list_tools", query, 4)
        assert recovered["status"] == "ok"
        assert "Read project choices" in recovered["tools"][0]["description"]
    finally:
        process.terminate()
        process.communicate(timeout=10)


def test_missing_mlip_configuration_cannot_start_transport(monkeypatch: Any) -> None:
    from servers import mlip

    monkeypatch.setattr(mlip, "REMOTE_RUNTIME_ROOT", "")
    monkeypatch.setattr(mlip, "REMOTE_MLIP_ROOT", "")
    monkeypatch.setattr(
        mlip, "run_remote_process", lambda **_kwargs: pytest.fail("transport invoked")
    )
    result = mlip._run_mlip_remote_command(
        arguments={},
        remote_command="true",
        timeout_seconds=1,
        tool_id="mlip_probe",
        side_effect_level="P0_readonly",
        selection=None,
    )
    assert result["failure_class"] == "remote_runtime_not_configured"


def test_installed_launcher_is_relocatable(tmp_path: Path) -> None:
    import json
    import subprocess

    from _mcp_test_helpers import initialize_mcp, mcp_request

    installer = importlib.import_module("install_portable_mcp")
    initial = tmp_path / "initial install"
    installer.install(initial)
    assert json.loads((initial / "mcp-config.json").read_text()) == {
        "mcpServers": {
            "chem-compute": {
                "command": sys.executable,
                "args": ["-I", str(initial / "launch.py")],
            }
        }
    }
    moved = tmp_path / "relocated install"
    initial.rename(moved)
    project = tmp_path / "real project"
    project.mkdir()
    env = clean_environment()
    env.pop("PYTHONPATH", None)
    inspection = subprocess.run(
        [sys.executable, "-I", str(moved / "launch.py"), "--runtime-probe"],
        cwd=project,
        env=env,
        capture_output=True,
        text=True,
        timeout=20,
        check=True,
    )
    origin = json.loads(inspection.stdout)
    assert origin["router_module"] == "tools/mcp/chem_mcp_server.py"
    assert origin["core_module"] == "packages/chem_compute_core/src/chem_compute_core/__init__.py"
    from tools.mcp.runtime_parity import probe_new_process

    assert probe_new_process(moved) == {"status": "ok", **origin}
    manifest = moved / "install-manifest.json"
    saved_manifest = manifest.with_suffix(".saved")
    manifest.rename(saved_manifest)
    try:
        unavailable = probe_new_process(moved)
        assert unavailable["status"] == "error" and "manifest_missing" in unavailable["stderr"]
    finally:
        saved_manifest.rename(manifest)
    process = subprocess.Popen(
        [sys.executable, "-I", str(moved / "launch.py")],
        cwd=project,
        env=env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        response = initialize_mcp(process)
        assert response["result"]["serverInfo"]["name"] == "chem-compute"
        response = mcp_request(
            process, {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}}
        )
        assert response["result"]["tools"]
        assert not (project / ".chem-compute").exists()
        assert not (moved / "design").exists()
        assert str(ROOT) not in (moved / "launch.py").read_text()
    finally:
        process.kill()
        process.communicate(timeout=10)


def test_install_manifest_catches_tampering_and_ships_project_assets(tmp_path: Path) -> None:
    import json
    import subprocess

    installer = importlib.import_module("install_portable_mcp")
    root = installer.install(tmp_path / "auditable-install")
    manifest = json.loads((root / "install-manifest.json").read_text())
    assert manifest["package_versions"]["chem-compute-core"]
    assert (root / "docs/MCP_USAGE.md").is_file()
    assert (root / "skills/chem-real-compute-orchestration/SKILL.md").is_file()
    assert (root / "skills/vasp-calculation-brain/SKILL.md").is_file()
    assert (root / "skills/vasp-calculation-brain/references/execution-authorization.md").is_file()
    assert (root / "skills/vasp-calculation-brain/index/vasp_knowledge.sqlite3").is_file()
    assert not (root / "prompts").exists()
    assert "--hash=sha256:" in (root / "requirements.txt").read_text()
    assert "mcp>=1.28.0,<2" in (root / "requirements.in").read_text()
    command = [sys.executable, "-I", str(root / "launch.py"), "--verify-install"]
    verified = subprocess.run(command, text=True, capture_output=True, check=True)
    assert json.loads(verified.stdout)["status"] == "ok"
    (root / "tools/mcp/chem_mcp_server.py").write_text("tampered")
    failed = subprocess.run(command, text=True, capture_output=True, check=False)
    assert failed.returncode != 0
    assert "installation_integrity_failed" in failed.stderr


@pytest.mark.parametrize("mode", ["assist", "reproducible"])
def test_project_plan_uses_project_entrypoints_without_research_packets(mode):
    from _mcp_router_helpers import load_chem_mcp_server

    router = load_chem_mcp_server()
    result = router.chem_compute_real_run_plan({"engine": "vasp", "execution_mode": mode})
    assert [step["step"] for step in result["steps"]] == [
        "prepare",
        "submit",
        "status",
        "collect",
        "analyze",
    ]
    assert all(step["tool"].startswith("chem_compute_project_") for step in result["steps"])
    assert not result["side_effects_executed"]
