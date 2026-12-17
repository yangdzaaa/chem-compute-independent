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
import subprocess
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any

_verified_digests: dict[tuple[Path, Path], str] = {}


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
    hashes = {"tools/mcp/" + name: digest for name, digest in file_hashes(runtime_root, "*.py").items()}
    for source in sorted(packages_root.glob("*/src")):
        prefix = source.relative_to(packages_root).as_posix() + "/"
        hashes.update({prefix + name: digest for name, digest in file_hashes(source, "*.py").items()})
    return _hash_inventory(hashes)


def compare_runtime_files(source_root: Path, installed_root: Path) -> dict[str, Any]:
    """Compare source and installed ``tools/mcp`` bytes without side effects."""
    source = file_hashes(source_root)
    installed = file_hashes(installed_root)
    missing = sorted(set(source) - set(installed))
    unexpected = sorted(set(installed) - set(source))
    drifted = sorted(
        name for name in set(source) & set(installed) if source[name] != installed[name]
    )
    return {
        "status": "match" if not (missing or unexpected or drifted) else "drift",
        "source_file_count": len(source),
        "installed_file_count": len(installed),
        "missing": missing,
        "unexpected": unexpected,
        "drifted": drifted,
        "source_sha256": hashlib.sha256(
            json.dumps(source, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest(),
        "installed_sha256": hashlib.sha256(
            json.dumps(installed, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest(),
    }


def probe_new_process(
    installed_root: Path,
    python_executable: str | None = None,
    *,
    include_origin: bool = False,
    include_binding: bool = False,
) -> dict[str, Any]:
    """Import the installed router in a fresh process and return its metadata."""
    installed_root = installed_root.resolve()
    runtime = (
        installed_root / "tools" / "mcp"
        if (installed_root / "tools" / "mcp").is_dir()
        else installed_root
    )
    environment = {
        name: value for name, value in os.environ.items()
        if name != "PYTHONPATH" and not name.startswith("CHEM_")
    }
    if include_origin:
        environment["CHEM_COMPUTE_RUNTIME_PROBE_ORIGIN"] = "1"
    bootstrap = (
        "import runpy, sys; from pathlib import Path; runtime, root = map(Path, sys.argv[1:]); "
        "sys.path[:0] = [str(runtime), str(root), "
        "*map(str, sorted((root / 'packages').glob('*/src')))]; "
        "sys.dont_write_bytecode = True; "
        "runpy.run_path(str(runtime / 'runtime_probe.py'), run_name='__main__')"
    )
    try:
        manager = installed_root / "launch_active.py"
        if manager.is_file():
            launch_probe = [str(manager), "--runtime-probe"]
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
            [python_executable or sys.executable, "-I", *launch_probe],
            cwd=installed_root,
            env=environment,
            capture_output=True,
            text=True,
            check=False,
            timeout=120,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"status": "error", "error_code": type(exc).__name__}
    if completed.returncode:
        return {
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
    payload["status"] = "ok"
    if include_origin and "runtime_root" not in payload and launch_probe[0] == "-c":
        payload["runtime_root"] = str(runtime)
    if include_binding:
        manager_root = installed_root if (installed_root / "active-release.json").is_file() else None
        registered = installed_root / "launch.py"
        if manager_root is None and registered.is_symlink():
            try:
                manager_root = registered.resolve(strict=True).parent
            except (OSError, RuntimeError):
                manager_root = None
        if manager_root is not None:
            state_path = manager_root / "active-release.json"
            try:
                state = json.loads(state_path.read_bytes())
                current = state["current"]
                if state.get("version") == "chem.compute.active-release.v1":
                    payload["active_binding"] = {
                        "manager_root": str(manager_root),
                        "release": current["release"],
                        "python": current["python"],
                        "release_id": current.get("release_id"),
                        "manifest_sha256": current.get("manifest_sha256"),
                    }
            except (OSError, UnicodeError, ValueError, TypeError, KeyError):
                payload["active_binding_error"] = "active_release_binding_unreadable"
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Compare source and installed Chem MCP runtime bytes."
    )
    parser.add_argument("source_root", type=Path, help="repository tools/mcp directory")
    parser.add_argument("installed_root", type=Path, help="release, manager, registered root, or installed tools/mcp")
    parser.add_argument("--python", dest="python_executable", default=None)
    args = parser.parse_args(argv)
    source_process = probe_new_process(
        args.source_root, args.python_executable, include_origin=True, include_binding=True
    )
    installed_process = probe_new_process(
        args.installed_root, args.python_executable, include_origin=True, include_binding=True
    )
    source_path = source_process.get("runtime_root")
    installed_path = installed_process.get("runtime_root")
    if source_path and installed_path:
        report = compare_runtime_files(Path(source_path), Path(installed_path))
    else:
        report = {"status": "unverified", "error_code": "runtime_probe_origin_unavailable"}
    report["source_process"] = source_process
    report["fresh_process"] = installed_process
    if source_process.get("status") == "ok" and installed_process.get("status") == "ok":
        report["process_version_match"] = source_process.get(
            "server_version"
        ) == installed_process.get("server_version")
    else:
        report["process_version_match"] = False
    print(json.dumps(report, ensure_ascii=True, sort_keys=True))
    return 0 if report["status"] == "match" and report["process_version_match"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
