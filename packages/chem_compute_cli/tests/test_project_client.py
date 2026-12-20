from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
from chem_compute_cli.main import app
from chem_compute_cli.project_client import call_project_action, resolve_manager_root
from typer.testing import CliRunner


def test_project_cli_calls_installed_facade_without_development_import(monkeypatch, tmp_path):
    import chem_compute_cli.project_client as client

    captured = []
    monkeypatch.setattr(
        client,
        "call_project_action",
        lambda action, args, **kwargs: captured.append((action, args)) or {"status": "planned"},
    )
    path = tmp_path / "request.json"
    path.write_text('{"project_root":"/explicit/project","task_id":"one"}')
    result = CliRunner().invoke(app, ["project", "status", "--request", str(path)])
    assert result.exit_code == 0, result.output
    assert captured[0][0] == "status" and captured[0][1]["task_id"] == "one"


@pytest.mark.parametrize(("payload", "code"), [
    ({"call_status": "error", "status": "error", "handler_executed": False}, 1),
    ({"isError": True, "content": []}, 1),
    ({"status": "failed", "scheduler_terminal_confirmed": True}, 0),
    ({"status": "partial", "tasks": []}, 0),
])
def test_project_cli_distinguishes_protocol_errors_from_job_outcomes(monkeypatch, tmp_path, payload, code):
    import chem_compute_cli.project_client as client

    monkeypatch.setattr(client, "call_project_action", lambda *args, **kw: payload)
    path = tmp_path / "request.json"
    path.write_text("{}")
    result = CliRunner().invoke(app, ["project", "status", "--request", str(path)])
    assert result.exit_code == code
    assert json.loads(result.stdout) == payload


def test_project_cli_reports_malformed_json_location(tmp_path):
    path = tmp_path / "request.json"
    path.write_text("{\n]")
    result = CliRunner().invoke(app, ["project", "status", "--request", str(path)])
    assert result.exit_code == 2
    assert "line 2" in result.output


def test_project_cli_flag_overrides_manager_environment(monkeypatch, tmp_path):
    import chem_compute_cli.project_client as client

    captured = []
    monkeypatch.setattr(
        client,
        "call_project_action",
        lambda action, args, **kwargs: captured.append(kwargs["manager_root"]) or {"status": "ok"},
    )
    request = tmp_path / "request.json"
    request.write_text("{}", encoding="utf-8")
    root = tmp_path / "flag-root"
    result = CliRunner().invoke(
        app,
        ["project", "tasks", "--request", str(request), "--manager-root", str(root)],
        env={"CHEM_COMPUTE_MANAGER_ROOT": str(tmp_path / "environment-root")},
    )
    assert result.exit_code == 0, result.output
    assert captured == [root]


def test_manager_root_resolver_platform_defaults_and_precedence(tmp_path):
    home = tmp_path / "home"
    mac = resolve_manager_root(platform_name="Darwin", home=home, environ={})
    linux = resolve_manager_root(
        platform_name="Linux",
        home=home,
        environ={"XDG_DATA_HOME": str(tmp_path / "xdg")},
    )
    windows = resolve_manager_root(
        platform_name="Windows",
        home=home,
        environ={"LOCALAPPDATA": str(tmp_path / "local-app-data")},
    )
    assert mac == home / "Library/Application Support/ChemCompute/manager"
    assert linux == tmp_path / "xdg/chem-compute/manager"
    assert windows == tmp_path / "local-app-data/ChemCompute/manager"

    environment_root = tmp_path / "environment-root"
    explicit_root = tmp_path / "explicit-root"
    assert resolve_manager_root(
        platform_name="Darwin",
        home=home,
        environ={"CHEM_COMPUTE_MANAGER_ROOT": str(environment_root)},
    ) == environment_root
    assert resolve_manager_root(
        explicit_root,
        platform_name="Darwin",
        home=home,
        environ={"CHEM_COMPUTE_MANAGER_ROOT": str(environment_root)},
    ) == explicit_root


def test_manager_root_resolver_uses_existing_legacy_layout_without_moving_it(tmp_path):
    home = tmp_path / "home"
    legacy = home / ".local/share/chem-compute"
    legacy.mkdir(parents=True)
    pointer = legacy / "active-release.json"
    pointer.write_text('{"current":{}}', encoding="utf-8")
    resolved = resolve_manager_root(platform_name="Darwin", home=home, environ={})
    assert resolved == legacy
    assert pointer.read_text(encoding="utf-8") == '{"current":{}}'

    canonical = home / "Library/Application Support/ChemCompute/manager"
    canonical.mkdir(parents=True)
    assert resolve_manager_root(platform_name="Darwin", home=home, environ={}) == canonical


def test_mac_managed_root_is_found_only_with_an_existing_install(tmp_path):
    root = tmp_path / "Chem_Compute" / "manager"
    root.mkdir(parents=True)
    assert resolve_manager_root(home=tmp_path, environ={}, platform_name="Darwin") != root
    (root / "launch_active.py").touch()
    (root / "active-release.json").touch()
    assert resolve_manager_root(home=tmp_path, environ={}, platform_name="Darwin") == root


def test_project_client_uses_temporary_home_default_manager(monkeypatch, tmp_path):
    import chem_compute_cli.project_client as client

    home = tmp_path / "home"
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    for key in ("CHEM_COMPUTE_MANAGER_ROOT", "XDG_DATA_HOME", "LOCALAPPDATA", "APPDATA"):
        monkeypatch.delenv(key, raising=False)
    root = resolve_manager_root(home=home, environ={})
    root.mkdir(parents=True)
    python = tmp_path / "python"
    python.write_text("test", encoding="utf-8")
    (root / "launch_active.py").write_text("test", encoding="utf-8")
    (root / "active-release.json").write_text(
        json.dumps({"current": {"python": str(python), "release": str(tmp_path / "release")}}),
        encoding="utf-8",
    )

    def run(command, **kwargs):
        assert command[0] == str(python)
        assert command[1] == "-I"
        return SimpleNamespace(returncode=0, stdout='{"status":"ok"}', stderr="")

    monkeypatch.setattr(client.subprocess, "run", run)
    assert call_project_action("tasks", {}, manager_root=None)["status"] == "ok"


@pytest.mark.parametrize(
    "action", ["status", "batch", "workflow", "recover", "advance", "vasp_assess", "monitor",
               "adjust_queue", "structure_screen", "rebuild_projection"]
)
def test_project_client_keeps_current_virtualenv_interpreter_and_routes_installed_runtime(
    monkeypatch, tmp_path, action
):
    import chem_compute_cli.project_client as client

    root = tmp_path / "manager"
    monkeypatch.setenv("TEST_PRIVATE_CONFIG", "must-stay-out-of-argv")
    root.mkdir()
    python = tmp_path / "python"
    python.write_text("test")
    (root / "launch_active.py").write_text("test")
    (root / "active-release.json").write_text(
        json.dumps({"current": {"python": str(python), "release": str(tmp_path / "release")}})
    )

    def run(command, **kwargs):
        assert command[0] == str(python) and command[1] == "-I"
        configuration = json.loads(command[-1])
        assert "must-stay-out-of-argv" not in str(command)
        assert configuration["args"] == ["-I", str(root / "launch_active.py")]
        request = json.loads(kwargs["input"])
        assert request["action"] == action
        return SimpleNamespace(returncode=0, stdout='{"status":"planned"}', stderr="")

    monkeypatch.setattr(client.subprocess, "run", run)
    assert call_project_action(action, {"task_id": "one"}, manager_root=root)["status"] == "planned"
