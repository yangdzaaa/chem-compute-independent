"""Exercise both migration passes with scoped files and an offline lease."""
from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys

import pytest
from _mcp_router_helpers import load_mcp_module
from _mcp_test_helpers import call_mcp_tool, initialize_mcp, start_mcp_server

pytestmark = pytest.mark.skipif(os.name != "posix", reason="POSIX migration adapter")


@pytest.fixture
def layout(tmp_path, monkeypatch):
    migration = load_mcp_module("project_layout_migration")
    auth = load_mcp_module("servers.authorization")
    project, root, evidence, clients = (tmp_path.resolve() / p for p in ("project", "remote", "evidence", "clients"))
    for directory in (project, root, evidence, clients):
        directory.mkdir()
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(evidence))
    monkeypatch.setenv("CHEM_COMPUTE_PROJECT_ROOT", str(project))
    monkeypatch.delenv("CHEM_COMPUTE_TASK_AUTHORITY_DSN", raising=False)
    (root / "old").mkdir()
    (root / "old" / "structure").write_text("candidate\n")
    for name, body in {
        "squeue": 'print(os.environ.get("FIXTURE_ACTIVE", ""))',
        "ssh": """
import shlex
assert sys.argv[-2] == "fixture.invalid"
shell, flags, command = shlex.split(sys.argv[-1])
assert (shell, flags) == ("bash", "-lc") and str(root) in command
assert "remote_migration_" in command
os.execv("/bin/bash", ["bash", "--noprofile", "--norc", "-c", command])
""",
        "stat": 'import getpass; print(getpass.getuser())',
        "readlink": 'print(Path(sys.argv[-1]).resolve())',
        "mv": """
source, dest = map(Path, sys.argv[-2:])
assert sys.argv[1:3] == ["-nT","--"]
assert source.resolve().is_relative_to(root) and dest.resolve().is_relative_to(root)
assert not dest.exists() and not dest.is_symlink()
source.rename(dest)
""",
    }.items():
        program = clients / name
        program.write_text(f"#!{sys.executable}\nimport os, sys\nfrom pathlib import Path\nroot=Path({str(root)!r})\n" + body)
        program.chmod(0o700)

    args = dict(project_root=str(project), target="fixture.invalid", remote_root=str(root), engine="vasp")
    lease = auth.authorization_create_project_lease({
        **{key: value for key, value in args.items() if key != "engine"},
        "evidence_root": str(evidence), "engines": ["vasp"], "allowed_operations": ["prepare"],
        "resource_budget": "max_nodes=1 max_ntasks=1", "walltime_budget": "max_walltime=00:10:00",
        "ttl_seconds": 3600,
    })
    assert lease["status"] == "ok", lease
    args.update(project_lease_path=lease["lease_path"], execute=True, view="organize",
                remote_layout_moves=[dict(source="old", destination="calculations/Cu", reason="bound test run")])
    calls = []

    def local(**kwargs):
        assert kwargs["target"] == "fixture.invalid"
        calls.append(kwargs["tool_id"])
        shell, flags, command = shlex.split(kwargs["remote_command"])
        assert (shell, flags) == ("bash", "-lc")
        p = subprocess.run(
            ["bash", "--noprofile", "--norc", "-c", command], cwd=root,
            env={**os.environ, "PATH": f"{clients}:{os.path.dirname(sys.executable)}:/usr/bin:/bin"},
            capture_output=True, text=True, timeout=15,
        )
        return dict(status="completed" if p.returncode == 0 else "failed", exit_code=p.returncode,
                    stdout=p.stdout, stderr=p.stderr)
    return migration, root, args, local, calls


def test_remote_move_requires_source_before_any_recovery(layout):
    migration, root, args, local, _ = layout
    dest = root / "calculations" / "Cu"
    dest.parent.mkdir()
    (root / "old").rename(dest)
    result = migration.organize_project(args, executor=local)
    assert result["status"] == "migration_pending", result
    assert result["moves"][0]["state"] == "blocked"
    assert (dest / "structure").read_text() == "candidate\n"


def test_denied_lease_cannot_issue_inventory(layout):
    migration, _, args, local, calls = layout
    args["project_lease_path"] += ".missing"
    result = migration.organize_project(args, executor=local)
    assert not calls
    assert not result.get("takeover_complete")


@pytest.mark.parametrize("fault", ["missing", "truncated", "empty", "wrong_state", "drift"])
def test_remote_move_requires_verified_second_receipt(layout, monkeypatch, fault):
    migration, root, args, local, calls = layout
    updates = []
    monkeypatch.setattr(migration, "rebind_records", lambda *a, **kw: updates.append(a))
    def broken(**kwargs):
        result = local(**kwargs)
        if len(calls) == 2:
            assert result["status"] == "completed", result
            if fault == "missing":
                return None
            if fault == "truncated":
                result["stdout_truncated"] = True
            elif fault == "empty":
                result["stdout"] = ""
            else:
                data = json.loads(result["stdout"])
                if fault == "wrong_state":
                    data["status"] = "skipped"
                else:
                    data["identity"]["structure"]["bytes"] += 1
                result["stdout"] = json.dumps(data)
        return result
    interrupted = migration.organize_project(args, executor=broken)
    assert not updates and not interrupted["takeover_complete"]
    assert not (root / "old").exists()
    recovered = migration.organize_project(args, executor=local)
    assert recovered["status"] == "organized" and len(updates) == 1, recovered
    assert (root / "calculations/Cu/structure").read_text() == "candidate\n"
    assert (root / "calculations").stat().st_mode & 0o077 == 0
    again = migration.organize_project(args, executor=local)
    assert again["status"] == "organized" and len(updates) == 1


@pytest.mark.parametrize("bad", [None, {}, {"stdout": "{}", "status": "completed", "exit_code": 0},
                                {"stdout": "{}", "status": "completed", "exit_code": 7}])
def test_incomplete_final_inventory_is_pending(layout, bad):
    migration, _, args, local, _ = layout
    def incomplete(**kwargs):
        return bad if kwargs["tool_id"] == "project-layout-inventory" else local(**kwargs)
    result = migration.organize_project(args, executor=incomplete)
    assert result["status"] == "migration_pending" and not result["takeover_complete"]


@pytest.mark.parametrize("path", ["old", "old/nested", "calculations/Cu"])
def test_active_path_protects_both_ends(layout, path, monkeypatch):
    migration, root, args, local, _ = layout
    monkeypatch.setenv("FIXTURE_ACTIVE", str(root / path))
    result = migration.organize_project(args, executor=local)
    assert result["moves"][0]["state"] == "pending_active", result
    assert (root / "old/structure").is_file() and not (root / "calculations/Cu").exists()


def test_remote_layout_rebind_only_updates_the_same_target(layout):
    migration, root, args, local, _ = layout
    backend, key, current = migration.layout_state(args)
    runs = {site: {"remote_target": site, "remote_workdir": str(root / "old"), "remote_name": "old"}
            for site in (args["target"], "other.invalid")}
    assert migration.save_layout_state(backend, key, current, {"runs": runs, "analyses": {}})
    result = migration.organize_project(args, executor=local)
    assert result["status"] == "organized", result
    saved = backend.read(key).payload["runs"]
    assert saved["other.invalid"] == runs["other.invalid"]
    assert saved[args["target"]]["remote_workdir"] == str(root / "calculations/Cu")
    assert saved[args["target"]]["remote_name"] == "Cu"


def test_layout_stdio_recovers_without_repeating_a_move(layout):
    _, root, args, _, _ = layout
    clients = root.parent / "clients"
    env = {
        "CHEM_COMPUTE_PROJECT_ROOT": args["project_root"], "CHEM_COMPUTE_TASK_AUTHORITY_DSN": "",
        "CHEM_COMPUTE_EVIDENCE_ROOT": str(root.parent / "evidence"),
        "CHEM_COMPUTE_COMMAND_SSH": str(clients / "ssh"), "CHEM_COMPUTE_EXECUTION_MODE": "assist",
        "CHEM_REMOTE_PROJECT_ROOTS": json.dumps({args["target"]: str(root)}),
        "PATH": f"{clients}:{os.path.dirname(sys.executable)}:/usr/bin:/bin",
    }
    tool = "chem_compute_project_tasks"
    with start_mcp_server("compute", env_overrides=env) as proc:
        initialize_mcp(proc)
        preview = call_mcp_tool(proc, tool, {**args, "execute": False}, 3)
        assert preview["status"] == "planned" and (root / "old").is_dir(), preview
        moved = call_mcp_tool(proc, tool, args, 4)
        assert moved["status"] == "organized", moved
    destination = root / "calculations/Cu/structure"
    inode = destination.stat().st_ino
    with start_mcp_server("compute", env_overrides=env) as proc:
        initialize_mcp(proc)
        saved = call_mcp_tool(proc, tool, args, 5)
    assert saved["takeover_complete"] and saved["migration_ref"] == moved["migration_ref"]
    assert destination.stat().st_ino == inode and destination.read_text() == "candidate\n"
