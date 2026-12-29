"""Read-only parity checks for the source and installed Chem MCP runtimes.

The checker never starts a scheduler or scientific backend.  Its optional
subprocess probe only imports the installed router module and reports its
catalog/version metadata.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any

_verified_digests: dict[tuple[Path, Path], str] = {}
DISCOVERY_TOOL = "chem_compute_list_tools"
# The installer uses this exact top-level list for the slim managed layout.
PACKAGING_SCRIPTS = ("install_portable_mcp.py", "manage_portable_mcp.py")
MANAGED_RELOCATIONS = {
    "manage_portable_mcp.py": "manage.py",
    "portable-requirements.in": "requirements.in",
    "portable-requirements.lock": "requirements.txt",
}
MANAGED_OMISSIONS = (*MANAGED_RELOCATIONS, "install_portable_mcp.py", "portable-extras",
                     "install_local_codex_mcp.ps1", "README.md")


def _hash_inventory(hashes: dict[str, str]) -> str:
    return hashlib.sha256(
        json.dumps(hashes, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def remember_verified_runtime(
    runtime_root: Path, packages_root: Path, hashes: dict[str, str]
) -> None:
    """Reuse file hashes already checked by the portable launcher in this process."""
    _verified_digests[(runtime_root, packages_root)] = _hash_inventory(hashes)


def _sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def file_hashes(root: Path, pattern: str = "*") -> dict[str, str]:
    """Return normalized relative file hashes for a runtime subtree."""
    root = root.resolve()
    if not root.is_dir():
        return {}
    return {
        path.relative_to(root).as_posix(): _sha256(path)
        for path in sorted(root.rglob(pattern))
        if path.is_file()
        and path.name != "install-manifest.json"
        and not path.name.startswith("._")
        and "__pycache__" not in path.parts
        and path.suffix not in {".pyc", ".pyo"}
    }


@lru_cache(maxsize=8)
def runtime_content_sha256(runtime_root: Path, packages_root: Path) -> str:
    """Identify all deployed Python implementations once per process.

    A fresh process reads its own bytes. Moving a handler away from the stdio
    entrypoint must not hide a changed implementation from the fallback version.
    The existing parity manifest hashing rules also exclude filesystem metadata.
    """
    verified = _verified_digests.get((runtime_root, packages_root))
    if verified is not None:
        return verified
    hashes = {
        "tools/mcp/" + name: digest for name, digest in file_hashes(runtime_root, "*.py").items()
        if name not in PACKAGING_SCRIPTS
    }
    for source in sorted(packages_root.glob("*/src")):
        prefix = source.relative_to(packages_root).as_posix() + "/"
        hashes.update({prefix + name: digest for name, digest in file_hashes(source, "*.py").items()})
    return _hash_inventory(hashes)


def compare_runtime_files(source_root: Path, installed_root: Path, *, managed: bool = False) -> dict[str, Any]:
    """Compare source and installed ``tools/mcp`` bytes without side effects."""
    source = file_hashes(source_root)
    installed = file_hashes(installed_root)
    packaging_only = []
    duplicates = set()
    if managed:
        # Compare the actual manager and dependency files at their deployed locations.
        for name, location in MANAGED_RELOCATIONS.items():
            if name in installed:
                duplicates.add(name)
                del installed[name]
            path = installed_root.parents[1] / location
            if path.is_file() and not path.is_symlink():
                installed[name] = _sha256(path)
        for name in sorted(source.keys() - installed.keys()):
            if name in MANAGED_RELOCATIONS:
                continue
            if name in MANAGED_OMISSIONS or (
                name.startswith("portable-extras/") and name.endswith((".in", ".lock"))
            ):
                packaging_only.append(name)
                del source[name]
    missing = sorted(set(source) - set(installed))
    unexpected = sorted((set(installed) - set(source)) | duplicates)
    drifted = sorted(
        name for name in set(source) & set(installed) if source[name] != installed[name]
    )
    return {
        "status": "match" if source and not (missing or unexpected or drifted) else "drift",
        "source_file_count": len(source),
        "installed_file_count": len(installed),
        "missing": missing,
        "unexpected": unexpected,
        "drifted": drifted,
        "packaging_only": packaging_only,
        "source_sha256": hashlib.sha256(
            json.dumps(source, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest(),
        "installed_sha256": hashlib.sha256(
            json.dumps(installed, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest(),
    }


def _active_release(state_path: Path, *, max_bytes: int | None = None) -> dict[str, Any]:
    if state_path.is_symlink() or state_path.is_junction() or not state_path.is_file():
        raise ValueError("invalid manager state")
    with state_path.open("rb") as stream:
        raw = stream.read(max_bytes + 1 if max_bytes else -1)
    if max_bytes and len(raw) > max_bytes:
        raise ValueError("manager state exceeds discovery budget")
    state = json.loads(raw)
    current = state["current"]
    if state["version"] != "chem.compute.active-release.v1" or not isinstance(current, dict) or not all(
        Path(current[field]).is_absolute() for field in ("release", "python")
    ):
        raise ValueError("invalid manager binding")
    return current


def managed_session_binding(release: Path) -> dict[str, str]:
    """Read the local manager pointer only. A path match is not a fresh handshake."""
    manager = release.parent.parent / "manager"
    try:
        if manager.is_symlink() or manager.is_junction():
            raise ValueError("linked manager")
        current = _active_release(manager / "active-release.json", max_bytes=1024 * 1024)
        if (not re.fullmatch(r"[0-9a-f]{32}", current["release_id"])
                or not re.fullmatch(r"[0-9a-f]{64}", current["manifest_sha256"])):
            raise ValueError("invalid active release identity")
    except (OSError, RuntimeError, ValueError, TypeError, KeyError):
        return {"status": "unverified", "next_action": "Verify the registered launcher before reconnecting."}
    if Path(current["release"]) == release:
        return {"status": "current_release", "compared": "release_path"}
    return {
        "status": "different_release",
        "compared": "release_path",
        "next_action": (
            "Keep in-flight calls on this connection. Reconnect through the registered launcher, "
            "check server_version and refresh the needed schemas. Reconcile uncertain writes before retrying."
        ),
    }


def _inspect_active_binding(launcher: Path, payload: dict[str, Any]) -> None:
    """Compare the current pointer with the release actually opened by the probe."""
    try:
        manager = launcher.resolve(strict=True)
        if manager.name == "launch.py":
            with manager.open(encoding="utf-8") as stream:
                if stream.readline().rstrip() != "# chem.compute.portable-manager-entry.v1":
                    return
                manager = Path(json.loads(stream.readline().removeprefix("# ")))
        if manager.name != "launch_active.py" or not manager.is_absolute():
            return
        current = _active_release(manager.with_name("active-release.json"))
        payload["active_binding"] = {
            "manager_root": str(manager.parent),
            "release": current["release"],
            "python": current["python"],
            "release_id": current.get("release_id"),
            "manifest_sha256": current.get("manifest_sha256"),
        }
    except (OSError, RuntimeError, UnicodeError, ValueError, TypeError, KeyError):
        payload["active_binding_error"] = "active_release_binding_unreadable"
        return
    observed = payload.get("probed_release")
    if observed is None:
        origin = payload.get("runtime_root")
        status = (
            "changed_during_probe"
            if origin and Path(origin) != Path(current["release"]) / "tools" / "mcp"
            else "legacy_probe"
        )
    else:
        matches = (
            Path(observed["release"]) == Path(current["release"])
            and Path(observed["python"]) == Path(current["python"])
            and all(
                current.get(field) in (None, observed[field])
                for field in ("release_id", "manifest_sha256")
            )
        )
        status = "confirmed" if matches else "changed_during_probe"
    payload["active_binding_status"] = status


def probe_new_process(
    installed_root: Path,
    python_executable: str | None = None,
    *,
    include_origin: bool = False,
    include_binding: bool = False,
) -> dict[str, Any]:
    """Import the installed router in a fresh process and return its metadata."""
    python = os.path.expanduser(python_executable or sys.executable)
    if os.path.dirname(python):
        # The probe changes cwd. Keep interpreter paths relative to the caller and
        # preserve a venv's executable symlink so Python still finds pyvenv.cfg.
        python = os.path.abspath(python)
    try:
        entrypoint = None
        if installed_root.name in {"launch.py", "launch_active.py"} and not installed_root.is_dir():
            entrypoint = installed_root.parent.resolve() / installed_root.name
            installed_root = entrypoint.parent
        else:
            installed_root = installed_root.resolve()
    except (OSError, RuntimeError, ValueError):
        return {"status": "error", "error_code": "runtime_layout_unavailable"}
    runtime = (
        installed_root / "tools" / "mcp"
        if (installed_root / "tools" / "mcp").is_dir()
        else installed_root
    )
    environment = {
        name: value for name, value in os.environ.items()
        if name != "PYTHONPATH" and not name.startswith("CHEM_")
    }
    if include_origin or include_binding:
        environment["CHEM_COMPUTE_RUNTIME_PROBE_ORIGIN"] = "1"
    if include_binding:
        environment["CHEM_COMPUTE_RUNTIME_PROBE_BINDING"] = "1"
    bootstrap = (
        "import runpy, sys; from pathlib import Path; runtime, root = map(Path, sys.argv[1:]); "
        "sys.path[:0] = [str(runtime), str(root), "
        "*map(str, sorted((root / 'packages').glob('*/src')))]; "
        "sys.dont_write_bytecode = True; "
        "runpy.run_path(str(runtime / 'runtime_probe.py'), run_name='__main__')"
    )
    try:
        manager = installed_root / "launch_active.py"
        if entrypoint is not None:
            launch_probe = [str(entrypoint), "--runtime-probe"]
        elif manager.is_file():
            launch_probe = [str(manager), "--runtime-probe"]
        elif (installed_root / "launch.py").is_file() and runtime == installed_root:
            launch_probe = [str(installed_root / "launch.py"), "--runtime-probe"]
        elif runtime.name == "mcp" and runtime.parent.name == "tools":
            project = runtime.parents[1]
            launcher = project / "launch.py"
            launch_probe = ["-c", bootstrap, str(runtime), str(project)]
            if launcher.is_file():
                source = launcher.read_text(encoding="utf-8")
                if (
                    source.startswith("# chem.compute.portable-manager-entry.v1\n")
                    or "--runtime-probe" in source
                ):
                    launch_probe = [str(launcher), "--runtime-probe"]
        else:
            return {"status": "error", "error_code": "runtime_layout_invalid"}
        completed = subprocess.run(
            [python, "-I", *launch_probe],
            cwd=installed_root,
            env=environment,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            check=False,
            timeout=120,
        )
    except (OSError, subprocess.TimeoutExpired, UnicodeError, ValueError) as exc:
        return {"status": "error", "error_code": type(exc).__name__}
    if completed.returncode:
        payload: dict[str, Any] = {}
        try:
            decoded = json.loads(completed.stdout) if completed.stdout.strip() else None
            if isinstance(decoded, dict):
                payload = decoded
        except json.JSONDecodeError:
            pass
        return {
            **payload,
            "status": "error",
            "returncode": completed.returncode,
            "stderr": completed.stderr[-2000:],
        }
    try:
        payload = json.loads(completed.stdout)
    except json.JSONDecodeError:
        return {
            "status": "error",
            "returncode": completed.returncode,
            "stdout": completed.stdout[-2000:],
        }
    if not isinstance(payload, dict):
        return {"status": "error", "error_code": "runtime_probe_invalid_response"}
    if payload.get("status", "ok") != "ok" or payload.get("error_code"):
        return {
            **payload, "status": "error", "returncode": completed.returncode,
            "error_code": payload.get("error_code") or "runtime_probe_failed",
        }
    if not isinstance(payload.get("server_version"), str) or not payload["server_version"].strip():
        return {"status": "error", "error_code": "runtime_probe_invalid_response"}
    if "runtime_content_sha256" in payload and (
        not isinstance(payload["runtime_content_sha256"], str)
        or not re.fullmatch("[0-9a-f]{64}", payload["runtime_content_sha256"])
    ):
        return {"status": "error", "error_code": "runtime_probe_invalid_digest"}
    if "runtime_content_sha256" in payload and "+sha256." in payload["server_version"]:
        suffix = payload["server_version"].partition("+sha256.")[2]
        if suffix != payload["runtime_content_sha256"][:12]:
            return {"status": "error", "error_code": "runtime_probe_version_mismatch"}
    payload["status"] = "ok"
    if include_origin and "runtime_root" not in payload and launch_probe[0] == "-c":
        payload["runtime_root"] = str(runtime)
    if include_origin or include_binding:
        error = _probe_identity_error(payload, runtime, launch_probe[0])
        if error:
            return {"status": "error", "error_code": error}
    if include_binding and launch_probe[0] != "-c":
        _inspect_active_binding(Path(launch_probe[0]), payload)
    if not include_origin:
        payload.pop("runtime_root", None)
    return payload


def _probe_identity_error(payload: dict[str, Any], runtime: Path, command: str) -> str | None:
    """Check the probed import against the release *before* using it for file reads."""
    binding = payload.get("probed_release")
    if "probed_release" in payload and (
        not isinstance(binding, dict)
        or not all(
            isinstance(binding.get(key), str) and binding[key].strip()
            for key in ("release", "python", "release_id", "manifest_sha256")
        )
        or not all(Path(binding[key]).is_absolute() for key in ("release", "python"))
        or not re.fullmatch("[0-9a-f]{64}", binding["manifest_sha256"])
    ):
        return "runtime_probe_invalid_binding"
    origin = payload.get("runtime_root")
    if "runtime_root" in payload and (
        not isinstance(origin, str) or not Path(origin).is_absolute() or "\x00" in origin
    ):
        return "runtime_probe_invalid_origin"
    if binding and origin and Path(origin) != Path(binding["release"]) / "tools" / "mcp":
        return "runtime_probe_origin_mismatch"
    if command == "-c":
        expected = runtime
    else:
        try:
            launcher = Path(command).resolve(strict=True)
            if launcher.name == "launch_active.py":
                return None  # The active pointer is checked separately.
            with launcher.open(encoding="utf-8") as stream:
                if stream.readline().rstrip() == "# chem.compute.portable-manager-entry.v1":
                    return None
            expected = launcher.parent / "tools" / "mcp"
        except (OSError, RuntimeError, UnicodeError, ValueError):
            return "runtime_layout_unavailable"
    if origin and Path(origin) != expected:
        return "runtime_probe_origin_mismatch"
    if binding and Path(binding["release"]) != expected.parents[1]:
        return "runtime_probe_origin_mismatch"
    return None


def session_transition(session_version: str, fresh_process: dict[str, Any]) -> dict[str, Any]:
    """Compare a version read from the running connection with a verified launch."""
    fresh_version = fresh_process.get("server_version")
    report = {"session_version": session_version, "fresh_version": fresh_version}
    if fresh_process.get("active_binding_status") == "changed_during_probe":
        return {
            **report, "status": "retry_probe",
            "next_action": "Run the probe again after activation or rollback finishes.",
        }
    if (
        fresh_process.get("status") != "ok" or not isinstance(fresh_version, str)
        or not fresh_version.strip() or fresh_process.get("error_code") or "active_binding_error" in fresh_process
    ):
        return {
            **report, "status": "fresh_launch_unverified",
            "next_action": "Verify the registered entrypoint and active release before switching sessions.",
        }
    discover = {"tool": "chem_compute_list_servers", "arguments": {"compact": True}}
    if not session_version.strip():
        return {
            **report, "status": "session_version_unverified",
            "next_action": "Read server_version on the existing connection and compare again.",
            "discovery_calls": [discover],
        }
    if session_version.strip() == fresh_version:
        return {**report, "status": "same_runtime_version"}
    return {
        **report, "status": "session_version_differs",
        "next_action": (
            "Open a fresh MCP connection through the same binding. "
            "Let in-flight calls finish on the original connection. "
            "Request full schemas by tool name and reconcile uncertain writes before retrying."
        ),
        "discovery_calls": [
            discover,
            {"tool": DISCOVERY_TOOL, "arguments": {"server": "compute", "detail": "names", "limit": 16}},
        ],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Compare source and installed Chem MCP runtime bytes."
    )
    parser.add_argument("source_root", type=Path, help="repository tools/mcp directory")
    parser.add_argument(
        "installed_root", type=Path, help="release, manager, registered root or launch script"
    )
    parser.add_argument("--python", dest="python_executable", default=None)
    parser.add_argument("--session-version", help="server_version from the running connection's list_servers")
    args = parser.parse_args(argv)
    source_process = probe_new_process(
        args.source_root, args.python_executable, include_origin=True, include_binding=True
    )
    installed_process = probe_new_process(
        args.installed_root, args.python_executable, include_origin=True, include_binding=True
    )
    source_path = source_process.get("runtime_root")
    installed_path = installed_process.get("runtime_root")
    failure = None
    for probe in (source_process, installed_process):
        if probe.get("status") != "ok" or "active_binding_error" in probe:
            failure = probe.get("error_code") or probe.get("active_binding_error") or "runtime_probe_failed"
            break
        if probe.get("active_binding_status") == "changed_during_probe":
            failure = "active_release_changed_during_probe"
            break
    if failure:
        report = {"status": "unverified", "error_code": failure}
    elif source_path and installed_path:
        report = compare_runtime_files(
            Path(source_path), Path(installed_path),
            managed=installed_process.get("managed_release") is True and installed_process.get("status") == "ok",
        )
    else:
        report = {"status": "unverified", "error_code": "runtime_probe_origin_unavailable"}
    report["source_process"] = source_process
    report["fresh_process"] = installed_process
    source_content = source_process.get("runtime_content_sha256")
    installed_content = installed_process.get("runtime_content_sha256")
    content_available = all(
        isinstance(value, str) and len(value) == 64 for value in (source_content, installed_content)
    )
    if not failure:
        report["process_version_match"] = source_process.get(
            "server_version"
        ) == installed_process.get("server_version")
        report["runtime_content_match"] = content_available and source_content == installed_content
    else:
        report["process_version_match"] = False
        report["runtime_content_match"] = False
    if args.session_version is not None:
        report["session_transition"] = session_transition(args.session_version, installed_process)
    matches = (
        report["status"] == "match" and report["process_version_match"]
        and report["runtime_content_match"]
    )
    report["parity_verified"] = matches
    if report["status"] == "match" and not matches:
        report["status"] = "drift" if content_available else "unverified"
        report["error_code"] = "runtime_identity_mismatch" if content_available else "runtime_content_unavailable"
    print(json.dumps(report, ensure_ascii=True, sort_keys=True))
    return 0 if matches else 1


if __name__ == "__main__":
    raise SystemExit(main())
