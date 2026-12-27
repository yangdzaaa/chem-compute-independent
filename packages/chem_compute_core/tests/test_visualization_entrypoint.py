"""Resolve the same VESTA executable in the preview and the runtime inventory."""

from types import SimpleNamespace

from _mcp_router_helpers import load_mcp_module


def test_bundle_fallback_never_launches_or_overrides_configured_tool(monkeypatch):
    module = load_mcp_module("servers.visualization")
    bundle = "/Applications/VESTA.app/Contents/MacOS/VESTA"
    monkeypatch.setattr(module, "sys", SimpleNamespace(platform="darwin"))
    monkeypatch.setattr(module, "local_command_path", lambda _: "vesta")

    def unexpected_launch(**kwargs):
        raise AssertionError("Preview must not start VESTA")

    monkeypatch.setattr(module, "run_process", unexpected_launch)
    monkeypatch.setattr(module, "shutil", SimpleNamespace(which=lambda cmd: cmd if cmd == bundle else None))
    preview = module.visualization_vesta_entrypoint({})
    assert preview["command"] == bundle and preview["available"] and not preview["launch"]
    assert module.visualization_profile({})["tools"]["vesta"] == preview["command"]
    monkeypatch.setattr(module, "local_command_path", lambda _: "/configured/VESTA")
    assert module.visualization_vesta_entrypoint({})["command"] == "/configured/VESTA"


def test_preview_reports_unavailable_command_without_launch(monkeypatch):
    module = load_mcp_module("servers.visualization")
    monkeypatch.setattr(module, "local_command_path", lambda _: "vesta")
    monkeypatch.setattr(module, "shutil", SimpleNamespace(which=lambda cmd: None))
    result = module.visualization_vesta_entrypoint({"launch": False})
    assert result["available"] is False
    assert result["launch"] is False
