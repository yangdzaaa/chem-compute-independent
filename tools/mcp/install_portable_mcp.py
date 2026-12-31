"""Create an independent MCP source snapshot on Windows, macOS or Linux."""

from __future__ import annotations

import argparse
import errno
import hashlib
import json
import os
import runpy
import shutil
import sqlite3
import stat
import subprocess
import sys
import tempfile
import tomllib
from collections.abc import Callable
from contextlib import closing, contextmanager, suppress
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

SOURCE_ROOT = Path(__file__).resolve().parents[2]
RUNTIME_LOCK_SUFFIX = ".runtime-lock.sqlite3"
REDIRECT_MARKER = "# chem.compute.portable-manager-entry.v1"
MANAGED_RELEASE_MARKER = ".chem-compute-managed-release"
_PARITY = Path(__file__).resolve().with_name("runtime_parity.py")
if _PARITY.resolve() != _PARITY or not _PARITY.is_file():
    raise ValueError("portable_source_missing_or_unsafe:tools/mcp/runtime_parity.py")
_POLICY = runpy.run_path(str(_PARITY))
_PACKAGING_SCRIPTS = tuple("tools/mcp/" + name for name in _POLICY["PACKAGING_SCRIPTS"])
WORKBENCH_ASSETS = (
    "analysis.html",
    "analysis.js",
    "analysis.css",
    "index.html",
    "app.js",
    "styles.css",
    "task_scope.js",
    "vendor/3dmol/3Dmol-min.js",
    "vendor/3dmol/source.json",
    "vendor/3dmol/LICENSE.txt",
    "vendor/3dmol/3Dmol-min.js.LICENSE.txt",
    "vendor/3dmol/DEPENDENCY_LICENSES.txt",
)
LAUNCHER = """from pathlib import Path
import contextlib
import hashlib
import importlib.machinery
import importlib.util
import json
import os
import runpy
import sqlite3
import stat
import sys
from functools import cache

root = Path(__file__).resolve().parent
runtime_lock_suffix = ".runtime-lock.sqlite3"
expected_release_id = "@RELEASE_ID@"
files_only = sys.argv[1:] == ["--verify-files"]
verify_mode = files_only or sys.argv[1:] == ["--verify-install"]
probe_mode = sys.argv[1:] == ["--runtime-probe"]

def fail(error_code, *, manifest_verified=False, relative=None):
    if verify_mode or probe_mode:
        payload = {
            "status": "failed",
            "error_code": error_code,
            "source_integrity_verified": False,
            "source_integrity_status": "not_checked",
            "manifest_integrity_verified": manifest_verified,
            "installed_integrity_verified": False,
            "runtime_handshake_verified": False,
            "runtime_handshake_status": "not_checked",
            "python": sys.executable,
        }
        if relative is not None:
            payload["affected_file"] = relative
        print(json.dumps(payload))
        print("installation_integrity_failed: " + error_code, file=sys.stderr)
        raise SystemExit(2)
    raise SystemExit("installation_integrity_failed: " + (relative or error_code))

try:
    manifest_path = root / "install-manifest.json"
    if manifest_path.is_symlink():
        fail("manifest_unsafe_path")
    manifest_raw = manifest_path.read_bytes()
    manifest = json.loads(manifest_raw)
except FileNotFoundError:
    fail("manifest_missing")
except (OSError, UnicodeError, json.JSONDecodeError):
    fail("manifest_unreadable_or_invalid_json")

if not isinstance(manifest, dict):
    fail("manifest_invalid_shape")
if "schema_version" in manifest and manifest.get("schema_version") != "chem.compute.portable-install.v1":
    fail("manifest_schema_version_unsupported")
files = manifest.get("files")
if "schema_version" in manifest:
    for field in ("source_commit", "source_tree_dirty"):
        if field not in manifest:
            fail("manifest_" + field + "_missing")
    if manifest["source_commit"] is not None and not isinstance(manifest["source_commit"], str):
        fail("manifest_source_commit_invalid")
    if manifest["source_tree_dirty"] is not None and not isinstance(manifest["source_tree_dirty"], bool):
        fail("manifest_source_tree_dirty_invalid")
if not isinstance(files, dict) or not files or "launch.py" not in files:
    fail("manifest_invalid_file_manifest", manifest_verified=True)
if manifest.get("release_id") != expected_release_id:
    fail("manifest_launcher_release_mismatch")
if os.environ.pop("CHEM_COMPUTE_EXPECTED_RELEASE_ID", expected_release_id) != expected_release_id:
    fail("manager_launcher_release_mismatch", manifest_verified=True)
manifest_digest = hashlib.sha256(manifest_raw).hexdigest()
if os.environ.pop("CHEM_COMPUTE_EXPECTED_MANIFEST_SHA256", manifest_digest) != manifest_digest:
    fail("manager_release_manifest_mismatch", manifest_verified=True)

# A read transaction excludes a cooperating installer until this server exits.
lock_path = root.with_name("." + root.name + runtime_lock_suffix)
if not verify_mode or (not files_only and lock_path.exists()):
    try:
        if lock_path.is_symlink():
            raise ValueError("runtime lock symlink")
        # New installs pre-create the guard. A relocated copy may need its own guard.
        if not lock_path.is_file():
            with contextlib.closing(sqlite3.connect(lock_path, timeout=3, isolation_level=None)) as setup:
                setup.execute("CREATE TABLE IF NOT EXISTS release_guard (id INTEGER)")
        runtime_lock = sqlite3.connect(
            lock_path.as_uri() + "?mode=ro", uri=True, timeout=0, isolation_level=None
        )
        runtime_lock.execute("BEGIN")
        if runtime_lock.execute("PRAGMA journal_mode").fetchone()[0] != "delete":
            raise ValueError("unexpected runtime guard journal mode")
        runtime_lock.execute("SELECT id FROM release_guard").fetchone()
        if manifest_path.read_bytes() != manifest_raw:
            raise ValueError("release changed during startup")
    except (OSError, sqlite3.Error, ValueError):
        if verify_mode or probe_mode:
            fail("portable_release_unavailable", manifest_verified=True)
        raise SystemExit(
            "portable_release_unavailable: installation changed or is being upgraded; "
            "retry launch, run verify, or use the manager entrypoint for live upgrades"
        ) from None

runtime_files = {}
os.environ.pop("CHEM_COMPUTE_SHARED_SKILLS_ROOT", None)
if manifest.get("shared_skills_root"):
    shared = Path(manifest["shared_skills_root"])
    if not shared.is_absolute() or (verify_mode and not (shared / "chem-knowledge/SKILL.md").is_file()):
        fail("shared_skills_unavailable", manifest_verified=True)
    os.environ["CHEM_COMPUTE_SHARED_SKILLS_ROOT"] = str(shared)
known_src = set()
hash_buffer = memoryview(bytearray(256 * 1024))
verified_bytes = 0
generated_caches = 0
@cache
def safe_parent(path):
    return path.resolve(strict=True) == path

for relative, expected in files.items():
    if not isinstance(expected, dict) or not isinstance(expected.get("sha256"), str):
        fail("manifest_invalid_file_manifest", manifest_verified=True, relative=relative)
    path = root / relative
    try:
        safe_path = (
            path.is_relative_to(root)
            and path.relative_to(root).as_posix() == relative
            and ".." not in path.parts
            and stat.S_ISREG(path.lstat().st_mode)
            and safe_parent(path.parent)
        )
        if safe_path:
            with path.open("rb", buffering=0) as handle:
                size = os.fstat(handle.fileno()).st_size
                matches = size == expected.get("bytes", size)
                if matches:
                    digest = hashlib.sha256()
                    while count := handle.readinto(hash_buffer):
                        digest.update(hash_buffer[:count])
                    matches = digest.hexdigest() == expected["sha256"]
        else:
            matches = False
    except (OSError, RuntimeError, ValueError):
        matches = False
    if not matches:
        fail("installed_file_integrity_failed", manifest_verified=True, relative=relative)
    verified_bytes += size
    if relative.endswith(".py"):
        if relative.startswith("tools/mcp/") and relative not in @PACKAGING_SCRIPTS@:
            runtime_files[relative] = expected["sha256"]
        elif relative.startswith("packages/"):
            parts = relative.split("/", 3)
            if len(parts) == 4 and parts[2] == "src":
                runtime_files[relative.removeprefix("packages/")] = expected["sha256"]
                known_src.add("/".join(parts[:3]))

# Check the selectable package roots and files as well as the hashes supplied by the manifest.
package_dirs = sorted((root / "packages").glob("*/src"))
for directory in package_dirs:
    relative = directory.relative_to(root).as_posix()
    if relative not in known_src:
        fail("installed_package_not_in_manifest", manifest_verified=True, relative=relative)

try:
    pending = [root]
    while pending:
        with os.scandir(pending.pop()) as directory:
            for entry in directory:
                if entry.is_symlink() or (os.name == "nt" and Path(entry.path).is_junction()):
                    fail("installed_file_integrity_failed", manifest_verified=True,
                         relative=Path(entry.path).relative_to(root).as_posix())
                if entry.is_dir(follow_symlinks=False):
                    pending.append(entry.path)
                elif entry.name.lower().endswith((".py", ".pyc", ".pyo", ".so", ".pyd")):
                    relative = Path(entry.path).relative_to(root).as_posix()
                    if relative in files:
                        continue
                    if entry.name.lower().endswith((".pyc", ".pyo")):
                        try:
                            source = Path(importlib.util.source_from_cache(entry.path))
                            source_relative = source.relative_to(root).as_posix()
                        except (NotImplementedError, ValueError, OSError):
                            source_relative = None
                        if source_relative in files and source.is_file():
                            generated_caches += 1
                            continue
                    fail("installed_file_not_in_manifest", manifest_verified=True, relative=relative)
except (OSError, RuntimeError, ValueError):
    fail("installed_file_inventory_unavailable", manifest_verified=True)

if (verify_mode and not files_only) or probe_mode:
    import importlib
    try:
        for dependency in (
            "mcp.server", "yaml", "jsonschema", "pydantic", "starlette", "uvicorn",
            "psycopg", "psycopg_pool",
        ):
            importlib.import_module(dependency)
    except ModuleNotFoundError as exc:
        print(json.dumps({
            "status": "failed",
            "error_code": "runtime_dependency_missing",
            "missing_dependency": exc.name,
            "python": sys.executable,
            "source_integrity_verified": False,
            "source_integrity_status": "not_checked",
            "manifest_integrity_verified": True,
            "installed_integrity_verified": True,
            "runtime_imports_verified": False,
            "runtime_handshake_verified": False,
            "runtime_handshake_status": "not_checked",
            "verified_files": len(files),
        }))
        raise SystemExit(2)
    except (ImportError, OSError) as exc:
        print(json.dumps({
            "status": "failed",
            "error_code": "runtime_dependency_import_failed",
            "dependency": dependency,
            "python": sys.executable,
            "exception_type": type(exc).__name__,
            "source_integrity_verified": False,
            "source_integrity_status": "not_checked",
            "manifest_integrity_verified": True,
            "installed_integrity_verified": True,
            "runtime_imports_verified": False,
            "runtime_handshake_verified": False,
            "runtime_handshake_status": "not_checked",
            "verified_files": len(files),
        }))
        raise SystemExit(2)
if verify_mode:
    print(json.dumps({
        "status": "ok",
        "release_root": str(root),
        "source_commit": manifest.get("source_commit"),
        "source_tree_dirty": manifest.get("source_tree_dirty"),
        "release_id": expected_release_id,
        "manifest_sha256": manifest_digest,
        "runtime_sha256": hashlib.sha256(
            json.dumps(runtime_files, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest(),
        "source_integrity_verified": False,
        "source_integrity_status": "not_checked",
        "manifest_integrity_verified": True,
        "installed_integrity_verified": True,
        "runtime_imports_verified": not files_only,
        "runtime_handshake_verified": False,
        "runtime_handshake_status": "not_checked",
        "verified_files": len(files),
        "verified_bytes": verified_bytes,
        "ignored_generated_caches": generated_caches,
    }))
    raise SystemExit(0)

os.environ["CHEM_COMPUTE_INSTALL_ROOT"] = str(root)
if manifest.get("shared_skills_root") and not probe_mode:
    # Resume unfinished retirements after a reboot, without polling on normal starts.
    import fcntl
    import subprocess
    manager = root.parent.parent / "manager"
    try:
        state = json.loads((manager / "active-release.json").read_bytes())
        if state.get("retiring") and state["current"]["manifest_sha256"] == manifest_digest:
            with (manager / ".retirement.lock").open("a") as gate:
                fcntl.flock(gate, fcntl.LOCK_EX | fcntl.LOCK_NB)
            subprocess.Popen(
                [sys.executable, "-I", str(root / "manage.py"), "_retire", str(manager)],
                cwd=manager, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL, start_new_session=True,
            )
    except (OSError, ValueError, KeyError, TypeError):
        pass
os.environ["CHEM_COMPUTE_REPO_ROOT"] = str(root)
# Checkout provenance is supplied by the manifest. An inherited developer override
# must not mask this installed runtime's actual content version.
os.environ.pop("CHEM_COMPUTE_SOURCE_COMMIT", None)
# Keep installed code immutable across starts and prevent cache files from outliving a release.
sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
# Isolated Python ignores that environment flag. Installed imports still compile
# from the verified source, even if an external child wrote a matching cache.
source_loader = importlib.machinery.SourceFileLoader
original_get_code = source_loader.get_code
release_prefix = str(root) + os.sep

def verified_source_code(loader, fullname):
    filename = loader.get_filename(fullname)
    if filename.startswith(release_prefix):
        relative = Path(filename).relative_to(root).as_posix()
        source = loader.get_data(filename)
        if hashlib.sha256(source).hexdigest() != files.get(relative, {}).get("sha256"):
            raise ImportError("installed_source_changed_since_verification: " + relative)
        return loader.source_to_code(source, filename)
    return original_get_code(loader, fullname)

source_loader.get_code = verified_source_code
sys.path[:0] = [str(root / "tools" / "mcp"), str(root)] + [str(p) for p in package_dirs]
from runtime_parity import remember_verified_runtime
remember_verified_runtime(root / "tools" / "mcp", root / "packages", runtime_files)
if sys.argv[1:2] == ["--workbench"]:
    sys.argv = [sys.argv[0], "--static-root", str(root / "apps" / "research_workbench"), *sys.argv[2:]]
    runpy.run_module("chem_compute_ops.workbench_runtime", run_name="__main__")
elif sys.argv[1:2] == ["--cli"]:
    sys.argv.pop(1)
    from chem_compute_cli.main import app
    app()
elif probe_mode:
    from runtime_probe import main as run_runtime_probe
    raise SystemExit(run_runtime_probe(managed=bool(manifest.get("shared_skills_root")), binding={
        "release": str(root),
        "python": sys.executable,
        "release_id": expected_release_id,
        "manifest_sha256": manifest_digest,
    }))
else:
    runpy.run_module("chem_mcp_server", run_name="__main__", alter_sys=True)
""".replace("@PACKAGING_SCRIPTS@", repr(_PACKAGING_SCRIPTS))


def _workbench_assets(source_root: Path, *, verify_hashes: bool = True) -> list[Path]:
    app = source_root / "apps" / "research_workbench"
    names = list(WORKBENCH_ASSETS)
    manifest_path = app / "workbench-assets" / "asset-manifest.json"
    if manifest_path.exists():
        if manifest_path.is_symlink() or not manifest_path.is_file():
            raise ValueError("workbench_asset_manifest_unsafe")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        files = manifest.get("files") if isinstance(manifest, dict) else None
        if (not isinstance(manifest, dict)
                or manifest.get("schema_version") != "chem_compute.workbench.assets.v1"
                or not isinstance(files, list) or len(files) > 2000
                or "workbench.html" not in files
                or any(not isinstance(name, str) or Path(name).is_absolute()
                       or ".." in Path(name).parts for name in files)):
            raise ValueError("workbench_asset_manifest_invalid")
        names.extend(files)
        names.append("workbench-assets/asset-manifest.json")
    elif (app / "workbench.html").exists():
        raise ValueError("workbench_asset_manifest_missing")
    paths = [app / name for name in dict.fromkeys(names)]
    for path in paths:
        if path.resolve() != path.absolute() or not path.is_file():
            raise ValueError("workbench_asset_missing_or_unsafe:" + path.name)
        if verify_hashes and manifest_path.exists():
            expected = manifest.get("sha256", {}).get(path.relative_to(app).as_posix())
            if expected is not None and _file_record(path)["sha256"] != expected:
                raise ValueError("workbench_asset_hash_mismatch:" + path.name)
    return paths


def _copy_workbench(
    source_root: Path, destination_root: Path, paths: list[Path], copy: Callable
) -> None:
    destination = destination_root / "apps" / "research_workbench"
    destination.mkdir(parents=True)
    for path in paths:
        target = destination / path.relative_to(source_root / "apps" / "research_workbench")
        target.parent.mkdir(parents=True, exist_ok=True)
        copy(path, target)


def _destination(install_root: Path) -> Path:
    root = install_root.expanduser().absolute()
    if root.is_symlink() or root.is_junction():
        raise ValueError("install_root_must_not_be_symlink")
    root = root.resolve()
    if root.is_relative_to(SOURCE_ROOT) or SOURCE_ROOT.is_relative_to(root):
        raise ValueError("install_root_must_be_outside_source_repository")
    if Path(sys.executable).absolute().is_relative_to(SOURCE_ROOT):
        raise ValueError(
            "installer_python_must_be_outside_source_repository: use an independent virtual environment"
        )
    return root


def _file_record(path: Path) -> dict:
    with path.open("rb") as stream:
        return {
            "sha256": hashlib.file_digest(stream, "sha256").hexdigest(),
            "bytes": os.fstat(stream.fileno()).st_size,
        }


def _copy_ignore(directory: str, names: list[str]) -> set[str]:
    ignored = shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo", ".*", "*.egg-info")(
        directory, names
    )
    # Private ChemExpert records and indexes are local data even for portable builds.
    knowledge = SOURCE_ROOT / ".codex/skills/chem-knowledge/assets/chemexpert-73"
    if Path(directory) == knowledge:
        ignored.update(shutil.ignore_patterns("*.json", "handbook.html")(directory, names))
    elif Path(directory) == knowledge / "integration":
        ignored.update(shutil.ignore_patterns("*.sqlite3*")(directory, names))
    for name in set(names) - ignored:
        path = Path(directory) / name
        metadata = path.lstat()
        if (
            not (stat.S_ISREG(metadata.st_mode) or stat.S_ISDIR(metadata.st_mode))
            or getattr(metadata, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
        ):
            raise ValueError(f"portable_source_unsafe:{path.relative_to(SOURCE_ROOT)}")
    return ignored


def _copy_source(path: Path, destination: Path, copy: Callable) -> None:
    if path.resolve() != path or not path.is_file():
        raise ValueError(f"portable_source_missing_or_unsafe:{path.relative_to(SOURCE_ROOT)}")
    copy(path, destination)


def _clone_large_asset(source: Path, target: Path) -> bool:
    """Use independent copy-on-write files for large macOS snapshot assets."""
    if sys.platform != "darwin" or source.stat().st_size < 8 * 1024 * 1024:
        return False
    import ctypes

    clone = getattr(ctypes.CDLL(None), "clonefile", None)
    # clonefile never replaces a destination. On unsupported volumes or
    # cross-device copies the existing exclusive-create path still applies.
    return clone is not None and clone(os.fsencode(source), os.fsencode(target), 0) == 0


def _write_snapshot(root: Path, launch_root: Path, *, managed: bool = False) -> None:
    workbench_assets = _workbench_assets(SOURCE_ROOT, verify_hashes=False)
    root.mkdir()
    requirements = {"mcp>=1.28.0,<2", "PyYAML>=6.0", "jsonschema>=4.23", "aiohttp>=3.12,<4"}
    versions = {}
    inventory = {}
    buffer = memoryview(bytearray(256 * 1024))

    def copy(path, destination):
        relative = Path(destination).relative_to(root).as_posix()
        if _clone_large_asset(Path(path), Path(destination)):
            inventory[relative] = _file_record(Path(path))
            return
        # Record the source bytes during copying. The staged launcher checks the destination.
        digest = hashlib.sha256()
        size = 0
        with open(path, "rb") as source, open(destination, "xb") as target:
            while read := source.readinto(buffer):
                data = buffer[:read]
                digest.update(data)
                size += target.write(data)
        shutil.copystat(path, destination)
        inventory[relative] = {
            "sha256": digest.hexdigest(), "bytes": size,
        }

    for package in sorted((SOURCE_ROOT / "packages").iterdir()):
        package_metadata = package / "pyproject.toml"
        source = package / "src"
        if not package_metadata.exists() and not source.exists():
            continue
        if source.resolve() != source or not source.is_dir() or not package_metadata.is_file():
            raise ValueError(f"portable_package_incomplete:{package.name}")
        destination = root / "packages" / package.name
        shutil.copytree(source, destination / "src", ignore=_copy_ignore, copy_function=copy)
        _copy_source(package_metadata, destination / "pyproject.toml", copy)
        metadata = tomllib.loads(package_metadata.read_text(encoding="utf-8"))
        versions[metadata["project"]["name"]] = metadata["project"]["version"]
        requirements.update(
            item
            for item in metadata["project"].get("dependencies", [])
            if not item.startswith("chem-compute-")
        )
        for name, dependencies in metadata["project"].get("optional-dependencies", {}).items():
            if managed:
                continue
            extras = root / "requirements-extras"
            extras.mkdir(exist_ok=True)
            lock_root = SOURCE_ROOT / "tools" / "mcp" / "portable-extras"
            stem = f"{package.name}-{name}"
            declared_extra = (lock_root / f"{stem}.in").read_text(encoding="utf-8")
            if declared_extra.splitlines() != dependencies:
                raise ValueError("portable_extra_lock_stale:" + stem)
            _copy_source(lock_root / f"{stem}.lock", extras / f"{stem}.txt", copy)
    workspace_file = SOURCE_ROOT / "pyproject.toml"
    if workspace_file.is_symlink():
        raise ValueError("portable_source_missing_or_unsafe:pyproject.toml")
    workspace = tomllib.loads(workspace_file.read_text(encoding="utf-8"))
    expected = {
        name for name, source in workspace["tool"]["uv"]["sources"].items()
        if source.get("workspace") is True
    }
    if difference := expected.symmetric_difference(versions):
        raise ValueError("portable_package_selection_mismatch:" + ",".join(sorted(difference)))
    mcp = SOURCE_ROOT / "tools" / "mcp"
    if managed:
        def runtime_ignore(directory, names):
            ignored = _copy_ignore(directory, names)
            if Path(directory) == mcp:
                ignored.update(_POLICY["MANAGED_OMISSIONS"])
            return ignored

        shutil.copytree(mcp, root / "tools" / "mcp", ignore=runtime_ignore, copy_function=copy)
    else:
        _copy_tree(mcp, root / "tools" / "mcp", copy)
    _copy_source(SOURCE_ROOT / "tools" / "design_kb.py", root / "tools" / "design_kb.py", copy)
    _copy_workbench(SOURCE_ROOT, root, workbench_assets, copy)
    assets_root = "apps/research_workbench"
    assets_manifest = root / assets_root / "workbench-assets/asset-manifest.json"
    if assets_manifest.is_file():
        asset_digests = json.loads(assets_manifest.read_bytes()).get("sha256", {})
        shipped_assets = _workbench_assets(root, verify_hashes=False)
        if [path.relative_to(root) for path in shipped_assets] != [
            path.relative_to(SOURCE_ROOT) for path in workbench_assets
        ]:
            raise ValueError("workbench_asset_manifest_changed_during_copy")
        for path in shipped_assets:
            relative = path.relative_to(root / assets_root).as_posix()
            expected_digest = asset_digests.get(relative)
            if (
                expected_digest is not None
                and inventory[f"{assets_root}/{relative}"]["sha256"] != expected_digest
            ):
                raise ValueError(f"workbench_asset_hash_mismatch:{relative}")
    if (SOURCE_ROOT / "schemas").is_dir():
        _copy_tree(SOURCE_ROOT / "schemas", root / "schemas", copy)
    (root / "docs").mkdir()
    reference = Path("docs/usage/VASP_INCAR_TAG_REFERENCE.md")
    (root / reference.parent).mkdir()
    _copy_source(SOURCE_ROOT / reference, root / reference, copy)
    skills = SOURCE_ROOT / ".codex" / "skills"
    if not managed:
        if (SOURCE_ROOT / "fixtures").is_dir():
            _copy_tree(SOURCE_ROOT / "fixtures", root / "fixtures", copy)
        for name in ("MCP_USAGE.md", "MCP_PORTABLE_INSTALL.md", "advanced-molecular-analysis.md",
                     "advanced-analysis-windows-handoff.md"):
            _copy_source(SOURCE_ROOT / "docs" / name, root / "docs" / name, copy)
        _copy_tree(skills, root / "skills", copy)
    elif not (skills / "chem-knowledge" / "SKILL.md").is_file():
        raise ValueError("shared_skills_unavailable")
    release_id = uuid4().hex
    (root / "launch.py").write_text(
        LAUNCHER.replace("@RELEASE_ID@", release_id), encoding="utf-8"
    )
    inventory["launch.py"] = _file_record(root / "launch.py")
    declared = (SOURCE_ROOT / "tools" / "mcp" / "portable-requirements.in").read_text(
        encoding="utf-8"
    )
    if set(declared.splitlines()) != requirements:
        raise ValueError(
            "portable_dependency_lock_stale: regenerate portable-requirements.in and lock"
        )
    for name, location in _POLICY["MANAGED_RELOCATIONS"].items():
        _copy_source(mcp / name, root / location, copy)
    for stem in (() if managed else ("gaussian-analysis", "visualization")):
        _copy_source(
            SOURCE_ROOT / "tools" / "mcp" / "portable-extras" / f"{stem}.lock",
            root / "requirements-extras" / f"{stem}.txt",
            copy,
        )
    # This fragment belongs to the destination computer and never changes the global config.
    config = {
        "mcpServers": {
            "chem-compute": {
                "command": sys.executable,
                "args": ["-I", str(launch_root / "launch.py")],
            }
        }
    }
    (root / "mcp-config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    try:
        commit = subprocess.check_output(
            ["git", "-C", str(SOURCE_ROOT), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        dirty = bool(subprocess.check_output(
            ["git", "-C", str(SOURCE_ROOT), "status", "--porcelain"],
            stderr=subprocess.DEVNULL,
        ))
    except (OSError, subprocess.CalledProcessError):
        commit, dirty = None, None
    manifest = {
        "schema_version": "chem.compute.portable-install.v1",
        **({"shared_skills_root": str(skills)} if managed else {}),
        "created_at": datetime.now(UTC).isoformat(),
        "source_commit": commit,
        "source_tree_dirty": dirty,
        "runtime_guard": "sqlite-shared-v1",
        "release_id": release_id,
        "package_versions": versions,
        "files": dict(sorted(inventory.items())),
    }
    (root / "install-manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )


def _copy_tree(source: Path, target: Path, copy: Callable = shutil.copy2) -> None:
    if source.resolve() != source or not source.is_dir():
        raise ValueError(f"portable_source_missing_or_unsafe:{source.relative_to(SOURCE_ROOT)}")
    shutil.copytree(source, target, ignore=_copy_ignore, copy_function=copy)


def _verify_candidate(root: Path) -> None:
    result = subprocess.run(
        [sys.executable, "-I", str(root / "launch.py"), "--verify-files"],
        cwd=root, capture_output=True, text=True, timeout=120,
        check=False,
    )
    try:
        receipt = json.loads(result.stdout)
    except json.JSONDecodeError:
        receipt = {}
    if (
        result.returncode
        or not isinstance(receipt, dict)
        or receipt.get("status") != "ok"
        or receipt.get("installed_integrity_verified") is not True
    ):
        affected = receipt.get("affected_file") if isinstance(receipt, dict) else None
        raise ValueError(
            f"portable_candidate_integrity_failed:{affected or result.stderr.strip() or 'invalid_receipt'}"
        )


def registered_manager_launcher(launcher: Path) -> Path | None:
    """Parse a generated registration entrypoint without executing it."""
    if launcher.is_symlink():
        raise ValueError("portable_manager_redirect_unsafe")
    if not launcher.is_file():
        return None
    with launcher.open(encoding="utf-8") as handle:
        if handle.readline().rstrip() != REDIRECT_MARKER:
            return None
        target = json.loads(handle.readline().removeprefix("# "))
    if not isinstance(target, str):
        raise ValueError("portable_manager_redirect_invalid")
    manager_launch = Path(target)
    if not manager_launch.is_absolute() or manager_launch.name != "launch_active.py":
        raise ValueError("portable_manager_redirect_invalid")
    return manager_launch


def _verify_manager_state(manage: dict, target: Path, binding: dict) -> None:
    if (
        target.is_symlink() or not target.is_file() or not isinstance(binding, dict)
        or not isinstance(binding.get("release"), str) or not isinstance(binding.get("python"), str)
    ):
        raise ValueError("portable_existing_manager_invalid")
    verified = manage["diagnose"](Path(binding["release"]), Path(binding["python"]))
    probe = verified.get("probe_output", {})
    if verified["status"] != "ok" or any(
        binding.get(key) not in (None, verified.get(key, probe.get(key)))
        for key in ("release_id", "manifest_sha256")
    ):
        raise ValueError("portable_existing_manager_invalid")


def _snapshot_existing_release(root: Path, destination: Path) -> None:
    manifest_path = root / "install-manifest.json"
    if manifest_path.is_symlink():
        raise ValueError("portable_migration_manifest_unsafe")
    raw = manifest_path.read_bytes()
    manifest = json.loads(raw)
    files = manifest.get("files") if isinstance(manifest, dict) else None
    if not isinstance(files, dict) or "launch.py" not in files:
        raise ValueError("portable_migration_manifest_invalid")
    for relative, expected in files.items():
        source = root / relative
        if (
            not isinstance(expected, dict)
            or not source.is_relative_to(root)
            or source.relative_to(root).as_posix() != relative
            or source.resolve(strict=True) != source or not source.is_file()
        ):
            raise ValueError(f"portable_migration_unsafe:{relative}")
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        found = _file_record(target)
        size = found["bytes"]
        if found["sha256"] != expected.get("sha256") or size != expected.get("bytes", size):
            raise ValueError(f"portable_migration_integrity_failed:{relative}")
    (destination / "install-manifest.json").write_bytes(raw)


def migrate_to_manager(install_root: Path, manager_root: Path, releases_root: Path) -> dict:
    """Switch future launches at a registered path while keeping its active code in place."""
    root = _destination(install_root)
    manager = _destination(manager_root)
    releases = _destination(releases_root)
    locations = (root, manager, releases)
    if any(a.is_relative_to(b) for a in locations for b in locations if a != b) or len(set(locations)) != 3:
        raise ValueError("portable_migration_requires_separate_roots")

    manage = runpy.run_path(str(SOURCE_ROOT / "tools" / "mcp" / "manage_portable_mcp.py"))
    launch = root / "launch.py"
    target = manager / "launch_active.py"
    checkpoint = releases / ".migration-ready.json"
    previous = releases / "previous"
    current = releases / "current"
    with _install_lock(root):
        if launch.is_symlink():
            raise ValueError("portable_migration_requires_plain_install")
        if redirect := registered_manager_launcher(launch):
            if redirect != target:
                raise ValueError("portable_migration_already_redirected")
            state = manage["_read_state"](manager / "active-release.json")
            binding = state.get("current")
            _verify_manager_state(manage, target, binding)
            return {
                "status": "already_migrated", "manager_root": str(manager),
                "registered_launcher": str(launch), "current": binding["release"],
            }
        if not launch.is_file() or (root / MANAGED_RELEASE_MARKER).exists():
            raise ValueError("portable_migration_requires_plain_install")
        original = {
            "entry": str(launch), "manager": str(manager), "releases": str(releases),
            "launcher_sha256": _file_record(launch)["sha256"],
            "manifest_sha256": _file_record(root / "install-manifest.json")["sha256"],
        }
        resumed = manager.exists() or releases.exists()
        try:
            if resumed:
                if checkpoint.is_symlink() or not checkpoint.is_file():
                    raise ValueError("portable_migration_roots_must_be_new")
                try:
                    prepared = json.loads(checkpoint.read_bytes())
                except (UnicodeError, json.JSONDecodeError) as error:
                    raise ValueError("portable_migration_checkpoint_invalid") from error
                if not isinstance(prepared, dict) or prepared.get("original") != original:
                    raise ValueError("portable_migration_checkpoint_mismatch")
                state = prepared.get("state")
                if not isinstance(state, dict):
                    raise ValueError("portable_migration_checkpoint_invalid")
                for field, directory in (("current", current), ("previous", previous)):
                    binding = state.get(field, {})
                    if not isinstance(binding, dict) or binding.get("release") != str(directory):
                        raise ValueError("portable_migration_checkpoint_mismatch")
                    _verify_manager_state(manage, target, binding)
            else:
                # The old process keeps resolving imports at the original root.
                releases.mkdir(parents=True)
                _snapshot_existing_release(root, previous)
                install(current)
                manage["activate"](manager, previous, Path(sys.executable))
                activated = manage["activate"](manager, current, Path(sys.executable))
                state = {key: activated[key] for key in ("version", "current", "previous")}
                if state["previous"]["release"] != str(previous):
                    raise ValueError("portable_migration_rollback_unverified")
                manage["_replace_text"](
                    checkpoint, json.dumps({"original": original, "state": state}), prefix=".migration-",
                )
            source = (
                f"{REDIRECT_MARKER}\n# {json.dumps(str(target))}\n"
                "import os, subprocess, sys\n"
                f"args = [sys.executable, '-I', {str(target)!r}, *sys.argv[1:]]\n"
                "if os.name != 'nt':\n    os.execv(sys.executable, args)\n"
                "raise SystemExit(subprocess.run(args, check=False).returncode)\n"
            )

            @manage["serialized_activation"]
            def publish(manager_path: Path) -> None:
                live = manage["_read_state"](manager_path / "active-release.json")
                if (
                    live != state
                    or _file_record(launch)["sha256"] != original["launcher_sha256"]
                    or _file_record(root / "install-manifest.json")["sha256"] != original["manifest_sha256"]
                ):
                    raise ValueError("portable_migration_binding_changed_before_publication")
                manage["_replace_text"](launch, source, prefix=".portable-redirect-")

            publish(manager)
        except Exception as exc:
            # Keep complete candidates for diagnosis. The registered entrypoint
            # changes only after both release paths and rollback have verified.
            raise ValueError(f"portable_migration_incomplete:{manager}:{releases}:{exc}") from exc
    return {
        "status": "migrated", "manager_root": str(manager),
        "registered_launcher": str(launch), "current": str(current), "previous": str(previous),
        "resumed": resumed,
    }


def recovery_candidates(root: Path) -> list[Path]:
    """List only same-parent backup directories without following links."""
    prefix = f".{root.name}.backup-"
    if not root.parent.is_dir():
        return []
    return sorted(
        path for path in root.parent.iterdir()
        if path.name.startswith(prefix)
        and not path.is_symlink() and not path.is_junction() and path.is_dir()
    )


def recover_interrupted_install(install_root: Path, backup: Path) -> Path:
    """Restore one explicitly selected backup into a vacant original path."""
    root = _destination(install_root)
    backup = backup.expanduser().absolute()
    if not root.parent.is_dir():
        raise ValueError("install_recovery_backup_not_a_candidate")
    with _install_lock(root):
        if (
            backup.is_symlink() or backup.is_junction()
            or backup.resolve() not in recovery_candidates(root)
        ):
            raise ValueError("install_recovery_backup_not_a_candidate")
        backup = backup.resolve()
        if root.exists() or root.is_symlink():
            raise ValueError("install_recovery_root_occupied")
        launcher = backup / "launch.py"
        manifest_path = backup / "install-manifest.json"
        if (
            launcher.is_symlink() or launcher.is_junction() or not launcher.is_file()
            or manifest_path.is_symlink() or manifest_path.is_junction() or not manifest_path.is_file()
        ):
            raise ValueError("install_recovery_backup_unsafe")
        try:
            manifest = json.loads(manifest_path.read_bytes())
        except ValueError as exc:
            raise ValueError("install_recovery_backup_integrity_failed:install-manifest.json") from exc
        if (
            not isinstance(manifest, dict)
            or manifest.get("schema_version") != "chem.compute.portable-install.v1"
            or not isinstance(files := manifest.get("files"), dict)
            or files.get("launch.py") != _file_record(launcher)
        ):
            raise ValueError("install_recovery_backup_integrity_failed")
        if manifest.get("runtime_guard") == "sqlite-shared-v1":
            try:
                _verify_candidate(backup)
            except ValueError as exc:
                detail = str(exc).partition(":")[2]
                raise ValueError(f"install_recovery_backup_integrity_failed:{detail}") from exc
        else:
            result = subprocess.run(
                [sys.executable, "-I", str(launcher), "--verify-install"], cwd=backup,
                capture_output=True, text=True, timeout=120, check=False,
            )
            try:
                reply = json.loads(result.stdout)
            except ValueError:
                reply = None
            if not isinstance(reply, dict) or reply.get("installed_integrity_verified") is not True:
                raise ValueError("install_recovery_backup_integrity_failed")
        with _session_guard(root):
            os.rename(backup, root)
    return root


@contextmanager
def _install_lock(root: Path):
    """Serialize writers and release the lock automatically if an installer is interrupted."""
    path = root.parent / f".{root.name}.install-lock"
    if path.is_symlink() or path.is_junction() or (path.exists() and not path.is_file()):
        raise ValueError("install_lock_unsafe")
    flags = os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0)
    with os.fdopen(os.open(path, flags, 0o600), "r+b") as stream:
        try:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError("install_in_progress") from exc
        except OSError as exc:
            if os.name == "nt" and exc.errno == errno.EACCES:
                raise ValueError("install_in_progress") from exc
            raise
        yield


@contextmanager
def _session_guard(root: Path):
    """Prevent replacement while a guarded process has this root on sys.path."""
    path = root.with_name("." + root.name + RUNTIME_LOCK_SUFFIX)
    if path.is_symlink() or path.is_junction() or (path.exists() and not path.is_file()):
        raise ValueError("install_runtime_lock_unsafe")
    try:
        with closing(sqlite3.connect(path, timeout=0, isolation_level=None)) as connection:
            connection.execute("CREATE TABLE IF NOT EXISTS release_guard (id INTEGER)")
            if connection.execute("PRAGMA journal_mode").fetchone()[0] != "delete":
                raise ValueError("install_runtime_lock_unavailable")
            connection.execute("BEGIN EXCLUSIVE")
            yield
    except sqlite3.Error as exc:
        if getattr(exc, "sqlite_errorcode", None) == sqlite3.SQLITE_FULL:
            raise OSError(errno.ENOSPC, "runtime guard storage is full") from exc
        if getattr(exc, "sqlite_errorcode", None) in {sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED}:
            raise ValueError("install_runtime_in_use") from exc
        raise ValueError("install_runtime_lock_unavailable") from exc


def _publish_new(root: Path, launch_root: Path, *, managed: bool = False) -> Path:
    if root.exists():
        raise ValueError("install_root_must_be_new: existing installations are never overwritten")
    backups = recovery_candidates(root)
    if backups:
        raise ValueError(f"install_recovery_required:{backups[0]}")
    with tempfile.TemporaryDirectory(prefix=f".{root.name}.stage-", dir=root.parent) as directory:
        staged = Path(directory) / "install"
        _write_snapshot(staged, launch_root, managed=managed)
        _verify_candidate(staged)
        if root.exists() or root.is_symlink():
            raise ValueError("install_root_must_be_new: install destination appeared during copy")
        with _session_guard(root):
            os.rename(staged, root)
    return root


def _shares_skills(root: Path) -> bool:
    state = root.parent.parent / "manager" / "active-release.json"
    return (root.parent.name == "releases" and state.is_file() and not state.is_symlink()
            and bool(json.loads(state.read_bytes()).get("shared_skills_root")))


def install(install_root: Path, *, managed: bool = False) -> Path:
    root = _destination(install_root)
    managed = managed or _shares_skills(root)
    if managed and (os.name != "posix" or root.parent.name != "releases"):
        raise ValueError("managed_install_requires_posix_releases_directory")
    root.parent.mkdir(parents=True, exist_ok=True)
    with _install_lock(root):
        return _publish_new(root, root, managed=managed)


def _preserve_existing_resources(root: Path, staged: Path) -> None:
    manifest_path = root / "install-manifest.json"
    if manifest_path.is_symlink() or (root / "launch.py").is_symlink():
        raise ValueError("install_root_not_managed_chem_compute_install")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    files = manifest.get("files") if isinstance(manifest, dict) else None
    if not isinstance(files, dict) or "launch.py" not in files:
        raise ValueError("install_root_not_managed_chem_compute_install")
    managed_dirs = {parent.as_posix() for name in files for parent in Path(name).parents}
    config = root / "mcp-config.json"
    for path in root.rglob("*"):
        name = path.relative_to(root).as_posix()
        if path.is_symlink() or path.is_junction():
            raise ValueError(f"install_root_unmanaged_resource:{name}")
        if path in (config, manifest_path) or name in files:
            if path.is_file():
                continue
            raise ValueError(f"install_root_unmanaged_resource:{name}")
        if path.is_dir() and name in managed_dirs:
            continue
        # Older launchers generated bytecode in deployed Python packages.
        cache = path if path.is_dir() else path.parent
        if (
            cache.name == "__pycache__"
            and cache.parent.relative_to(root).as_posix() in managed_dirs
            and (path.is_dir() or path.suffix == ".pyc")
        ):
            continue
        raise ValueError(f"install_root_unmanaged_resource:{name}")
    if config.is_file():
        shutil.copy2(config, staged / config.name)


def install_overwrite(install_root: Path) -> Path:
    """Replace an existing managed Chem Compute install safely."""

    root = _destination(install_root)
    if _shares_skills(root):
        raise ValueError("install_managed_release_requires_manager")
    root.parent.mkdir(parents=True, exist_ok=True)
    with _install_lock(root):
        return _replace_managed_install(root)


def _replace_managed_install(root: Path) -> Path:
    if not root.exists():
        return _publish_new(root, root)
    if not root.is_dir():
        raise ValueError("install_root_must_be_directory")
    if registered_manager_launcher(root / "launch.py") or (root / MANAGED_RELEASE_MARKER).exists():
        raise ValueError("install_managed_release_requires_manager")
    if (root / "active-release.json").exists() or (root / "launch_active.py").exists():
        raise ValueError("install_root_is_manager")
    if not (root / "install-manifest.json").is_file() or not (root / "launch.py").is_file():
        raise ValueError("install_root_not_managed_chem_compute_install")

    # Avoid copying the payload when a running client already pins the original root.
    # Reacquire before publication because a reader may open while the copy is staged.
    with _session_guard(root):
        pass
    with tempfile.TemporaryDirectory(prefix=f".{root.name}.stage-", dir=root.parent) as directory:
        staged = Path(directory) / "install"
        _write_snapshot(staged, root)
        _verify_candidate(staged)
        with _session_guard(root):
            _preserve_existing_resources(root, staged)
            backup = Path(tempfile.mkdtemp(prefix=f".{root.name}.backup-", dir=root.parent))
            backup.rmdir()
            os.replace(root, backup)
            try:
                os.replace(staged, root)
            except BaseException:
                try:
                    os.replace(backup, root)
                except OSError as exc:
                    raise RuntimeError(f"install_recovery_required:{backup}") from exc
                raise
        # The new root is already committed. Keep any residual backup for diagnosis.
        with suppress(OSError):
            shutil.rmtree(backup, onexc=_remove_readonly_backup)
    return root


def _remove_readonly_backup(operation, path, error) -> None:
    if os.name != "nt" or not isinstance(error, PermissionError) or Path(path).is_symlink():
        raise error
    os.chmod(path, stat.S_IWRITE)
    operation(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--install-root", required=True, type=Path)
    arguments = parser.parse_args()
    root = install(arguments.install_root)
    print(
        json.dumps(
            {
                "install_root": str(root),
                "config_fragment": str(root / "mcp-config.json"),
                "requirements": str(root / "requirements.txt"),
                "global_config_changed": False,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
