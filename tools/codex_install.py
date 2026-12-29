"""Codex-facing installer for the current Chem Compute project.

This bootstrap interface deliberately has no third-party imports.  It can run
before the project environment exists and reports missing Python distributions
instead of installing them.  It never edits Codex configuration or installs
cluster software.
"""

from __future__ import annotations

import argparse
import errno
import importlib.metadata
import json
import os
import platform
import re
import runpy
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
MIN_PYTHON = (3, 12)
_REQUIREMENT_NAME = re.compile(
    r"^([A-Za-z0-9][A-Za-z0-9_.-]*)(?:\[([^]]+)\])?(?:[<>=!~].*)?$"
)
_STORAGE_ERRNOS = {errno.ENOSPC, getattr(errno, "EDQUOT", errno.ENOSPC)}


def _requirement_names(path: Path) -> list[str]:
    names: list[str] = []
    if not path.is_file():
        return names
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or line.startswith("--"):
            continue
        match = _REQUIREMENT_NAME.match(line)
        if match:
            name, extras = match.groups()
            names.append(name)
            if (
                name.casefold() == "psycopg"
                and extras
                and "pool" in {item.strip().casefold() for item in extras.split(",")}
            ):
                names.append("psycopg-pool")
    return sorted(dict.fromkeys(names), key=str.casefold)


def _trusted_manager_link(launch: Path) -> tuple[Path, str, dict[str, Any]] | None:
    """Recognize one direct link to our generated, manifest-checking manager."""
    try:
        link_target = launch.parent / launch.readlink()
        manager_root = link_target.parent.resolve(strict=True)
        if manager_root != Path(os.path.abspath(link_target.parent)):
            return None
        target = manager_root / link_target.name
        if (
            target.name != "launch_active.py"
            or target.is_symlink() or target.is_junction() or not target.is_file()
            or manager_root.is_relative_to(ROOT)
            or launch.parent.is_relative_to(manager_root)
        ):
            return None
        state_path = manager_root / "active-release.json"
        if state_path.is_symlink() or state_path.is_junction() or not state_path.is_file():
            return None
        state = json.loads(state_path.read_bytes())
        current = state["current"]
        release = Path(current["release"])
        python = Path(current["python"])
        if (
            state.get("version") != "chem.compute.active-release.v1"
            or not release.is_absolute() or not python.is_absolute()
            or release.resolve(strict=True) != release or not release.is_dir()
            or release.is_relative_to(ROOT)
            or manager_root.is_relative_to(release)
            or launch.parent.is_relative_to(release)
            or not re.fullmatch(r"[a-f0-9]{32}", current["release_id"])
            or not re.fullmatch(r"[a-f0-9]{64}", current["manifest_sha256"])
        ):
            return None
        manager = runpy.run_path(str(ROOT / "tools/mcp/manage_portable_mcp.py"))
        launcher_sources = manager["_manager_launcher_sources"]
        expected, _ = launcher_sources()
        previous_guarded, _ = launcher_sources(probe_diagnostics=False)
        if target.read_text(encoding="utf-8") not in {expected, previous_guarded}:
            return None
    except (OSError, RuntimeError, ValueError, TypeError, KeyError):
        return None
    binding = {key: current[key] for key in ("release", "python", "release_id", "manifest_sha256")}
    verification_source, _ = launcher_sources(binding=binding)
    return target, verification_source, binding


def _distribution_status(name: str) -> dict[str, Any]:
    try:
        version = importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return {"name": name, "status": "missing", "version": None}
    return {"name": name, "status": "installed", "version": version}


def _python_status() -> dict[str, Any]:
    current = tuple(sys.version_info[:2])
    supported = current >= MIN_PYTHON
    return {
        "version": platform.python_version(),
        # Resolving a venv symlink selects the base Python and loses its libraries.
        "executable": str(Path(sys.executable).absolute()),
        "supported": supported,
        "required": ">=3.12",
    }


def build_check_report(source_root: Path = ROOT) -> dict[str, Any]:
    source_root = source_root.expanduser().resolve()
    missing_source = [
        name
        for name in (
            "tools/mcp/install_portable_mcp.py",
            "tools/mcp/portable-requirements.in",
            "tools/mcp/portable-requirements.lock",
            "pyproject.toml",
            "packages",
            "apps/research_workbench/index.html",
            "apps/research_workbench/app.js",
            "apps/research_workbench/styles.css",
            "apps/research_workbench/task_scope.js",
            "apps/research_workbench/workbench.html",
            "apps/research_workbench/workbench-assets/asset-manifest.json",
            "apps/research_workbench/vendor/3dmol/3Dmol-min.js",
            "apps/research_workbench/vendor/3dmol/source.json",
            "apps/research_workbench/vendor/3dmol/LICENSE.txt",
            "apps/research_workbench/vendor/3dmol/3Dmol-min.js.LICENSE.txt",
            "apps/research_workbench/vendor/3dmol/DEPENDENCY_LICENSES.txt",
        )
        if not (source_root / name).exists()
    ]
    requirements_path = source_root / "tools" / "mcp" / "portable-requirements.in"
    locked_requirements_path = source_root / "tools" / "mcp" / "portable-requirements.lock"
    dependencies = [_distribution_status(name) for name in _requirement_names(requirements_path)]
    missing = [item["name"] for item in dependencies if item["status"] == "missing"]
    python = _python_status()
    return {
        "schema_version": "chem.compute.codex_install_check.v1",
        "status": "invalid_source"
        if missing_source
        else "ready"
        if python["supported"] and not missing
        else "needs_attention",
        "source_root": str(source_root),
        "missing_source_paths": missing_source,
        "platform": platform.system(),
        "python": python,
        "project_dependencies": dependencies,
        "dependency_check": "distribution_presence_only",
        "optional_services": optional_services_report(),
        "missing_python_dependencies": missing,
        "managed_scope": [
            "current Chem Compute source packages",
            "project-owned MCP runtime",
            "scientific web workbench static assets and independent project service",
            "schemas, fixtures, skills, and installation metadata",
        ],
        "not_managed": [
            "Codex global configuration",
            "VASP, Gaussian, Slurm, MPI, GROMACS, and other cluster software",
            "optional scientific Python environments",
            "real project data and execution evidence",
            "MinIO, Qdrant and Redis server binaries, processes and data directories",
        ],
        "next_actions": [
            {
                "kind": "provide_source",
                "required": True,
                "automatic": False,
                "message": "请提供包含安装器、依赖清单和 packages 的完整项目源码。",
            }
        ]
        if missing_source
        else _next_actions(
            python_supported=bool(python["supported"]),
            missing=missing,
            requirements_path=locked_requirements_path,
        ),
    }


def optional_services_report() -> dict[str, Any]:
    """Bootstrap stays stdlib-only; package presence never implies service readiness."""
    path = Path(os.environ.get("CHEM_COMPUTE_SERVICES_CONFIG") or
                Path.home() / ".config" / "chem-compute" / "services.json").expanduser()
    result = {"config_path": str(path), "config_exists": path.is_file(),
              "server_installation": "not_checked", "running": "not_checked",
              "authentication": "not_checked", "workflow_usage": "project_specific",
              "feature_validation": "not_checked",
              "next_action": "chem-compute services status --project <project> --probe"}
    if path.is_file():
        try:
            catalog = json.loads(path.read_text(encoding="utf-8"))
            result["configured_services"] = [name for name in ("minio", "qdrant", "redis")
                                              if name in catalog.get("services", {})]
        except (ValueError, OSError, AttributeError):
            result["configuration_status"] = "invalid"
    return result


def _command(argv: list[str]) -> str:
    if platform.system() == "Windows":
        return "& " + " ".join("'" + part.replace("'", "''") + "'" for part in argv)
    return shlex.join(argv)


def _next_actions(
    *, python_supported: bool, missing: list[str], requirements_path: Path
) -> list[dict[str, Any]]:
    actions: list[dict[str, Any]] = []
    if not python_supported:
        actions.append(
            {
                "kind": "install_python",
                "required": True,
                "automatic": False,
                "message": "请先提供 Python 3.12 或更新版本, 再重新运行安装接口。",
            }
        )
    if missing:
        argv = [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--require-hashes",
            "-r",
            str(requirements_path),
        ]
        actions.append(
            {
                "kind": "install_python_dependencies",
                "required": True,
                "automatic": False,
                "message": "安装副本后, 请由用户决定是否安装缺失的 Python 库。",
                "command": _command(argv),
                "argv": argv,
                "packages": missing,
            }
        )
    if python_supported and not missing:
        actions.append(
            {
                "kind": "install_project",
                "required": False,
                "automatic": True,
                "message": "可以安装当前 Chem Compute 项目副本。",
            }
        )
    return actions


def _load_installer(source_root: Path):
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "chem_compute_portable_installer", source_root / "tools/mcp/install_portable_mcp.py"
    )
    if spec is None or spec.loader is None:
        raise RuntimeError("portable_installer_unavailable")
    installer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(installer)
    return installer


def install_project(
    install_root: Path,
    source_root: Path = ROOT,
    *,
    overwrite: bool = False,
    managed: bool = False,
) -> dict[str, Any]:
    source_root = source_root.expanduser().resolve()
    install_root = install_root.expanduser().absolute()
    report = build_check_report(source_root)
    if report["missing_source_paths"]:
        return {
            **report,
            "operation": "install",
            "status": "blocked_source",
            "install_root": str(install_root),
        }
    if not report["python"]["supported"]:
        return {
            **report,
            "operation": "install",
            "status": "blocked_python",
            "install_root": str(install_root.resolve()),
        }

    try:
        installer = _load_installer(source_root)
        install_function = installer.install_overwrite if overwrite else installer.install
        if managed and overwrite:
            raise ValueError("managed_install_requires_new_release")
        installed = Path(install_function(install_root, **({"managed": True} if managed else {})))
    except Exception as exc:  # pragma: no cover - exact installer errors vary by platform
        result = {
            **report,
            "operation": "install",
            "status": "failed",
            "install_root": str(install_root.resolve()),
            "error": f"{type(exc).__name__}: {exc}",
        }
        category = str(exc).split(":", 1)[0]
        if category in {"install_managed_release_requires_manager", "install_root_is_manager"}:
            result.update(error_code=category, repair_hint="另建发行目录。使用 manager activate 切换版本。")
        elif category == "install_runtime_in_use":
            result.update(
                error_code=category,
                repair_hint="当前副本有运行中的会话。等会话正常退出后重试。在线升级使用 manager 切换发行目录。",
            )
        elif category == "install_recovery_required":
            result.update(
                error_code=category,
                recovery_candidates=[
                    str(path) for path in installer.recovery_candidates(install_root.resolve())
                ],
                repair_hint="原路径缺失时选定可信备份。运行 recover --install-root <原路径> --backup <备份>。",
            )
        elif isinstance(exc, OSError) and exc.errno in _STORAGE_ERRNOS:
            result.update(error_code="insufficient_storage", repair_hint="释放目标卷的可用空间后重试安装。")
        elif category in {"install_in_progress", "install_lock_unsafe", "install_root_must_not_be_symlink"}:
            result.update(error_code=category, repair_hint="核对安装目录及锁路径。已有安装在进行时等其结束再重试。")
        return result

    installed_requirements = installed / "requirements.txt"
    launch_argv = [sys.executable, "-I", str(installed / "launch.py")]
    verify_argv = [sys.executable, "-I", str(installed / "launch.py"), "--verify-install"]
    dependency_argv = [
        sys.executable,
        "-m",
        "pip",
        "install",
        "--require-hashes",
        "-r",
        str(installed_requirements),
    ]
    result = report.copy()
    manifest = installed / "install-manifest.json"
    if manifest.is_file() and (shared := json.loads(manifest.read_bytes()).get("shared_skills_root")):
        result["shared_skills_root"] = shared
        result["managed_scope"] = [
            "schemas and installation metadata" if item.startswith("schemas,") else item
            for item in result["managed_scope"]
        ]
    result["next_actions"] = [
        action
        for action in _next_actions(
            python_supported=True,
            missing=result["missing_python_dependencies"],
            requirements_path=installed_requirements,
        )
        if action["kind"] != "install_project"
    ] + [
        {
            "kind": "verify_install",
            "required": True,
            "automatic": True,
            "message": "依赖就绪后验证副本的完整性和启动环境。",
            "argv": verify_argv,
            "command": _command(verify_argv),
        }
    ]
    result.update(
        {
            "operation": "install",
            "status": "installed_needs_dependencies"
            if report["missing_python_dependencies"]
            else "installed",
            "install_root": str(installed),
            "overwrite": overwrite,
            "launch_argv": launch_argv,
            "launch_command": _command(launch_argv),
            "verify_argv": verify_argv,
            "verify_command": _command(verify_argv),
            "workbench_argv": [sys.executable, "-I", str(installed / "launch.py"), "--workbench"],
            "workbench_projection_required": True,
            "project_workbench_argv": [
                sys.executable, "-I", str(installed / "launch.py"), "--cli", "workbench", "start",
            ],
            "project_workbench_project_required": False,
            "dependency_argv": dependency_argv if report["missing_python_dependencies"] else None,
            "dependency_hint": (
                _command(dependency_argv) if report["missing_python_dependencies"] else None
            ),
            "codex_config_changed": False,
        }
    )
    if overwrite:
        retained = installer.recovery_candidates(installed)
        if retained:
            result["retained_backup_paths"] = [str(path) for path in retained]
    return result


def recover_install(install_root: Path, backup: Path) -> dict[str, Any]:
    try:
        restored = _load_installer(ROOT).recover_interrupted_install(install_root, backup)
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        result = {"operation": "recover", "status": "failed", "error": str(exc)}
        cause = exc.__cause__ or exc
        if isinstance(cause, OSError) and cause.errno in _STORAGE_ERRNOS:
            result.update(
                error_code="insufficient_storage",
                repair_hint="释放目标卷的可用空间后重试恢复。保留选定备份和原路径状态。",
            )
        else:
            hints = {
                "install_recovery_backup_not_a_candidate": "从 install 返回的同级候选中选定已知备份。",
                "install_recovery_root_occupied": "保留原路径内容并运行 verify 核对当前副本。",
                "install_recovery_backup_unsafe": "选用启动器和清单均为普通文件的可信备份。",
                "install_recovery_backup_integrity_failed": "保留此备份。核对受影响的文件或改选已验证的备份。",
                "install_in_progress": "等同一路径的安装或恢复结束后重试。",
                "install_runtime_in_use": "等该路径上的会话正常退出后重试。",
            }
            code, _, detail = str(exc).partition(":")
            if code in hints:
                result.update(error_code=code, repair_hint=hints[code])
                if code == "install_recovery_backup_integrity_failed" and detail:
                    result["integrity_detail"] = detail
        return result
    return {
        "operation": "recover",
        "status": "recovered",
        "install_root": str(restored),
        "codex_config_changed": False,
    }


def migrate_install(install_root: Path, manager_root: Path, releases_root: Path) -> dict[str, Any]:
    try:
        result = _load_installer(ROOT).migrate_to_manager(install_root, manager_root, releases_root)
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        result = {"operation": "migrate", "status": "failed", "error": str(exc)}
        cause = exc.__cause__ or exc
        if isinstance(cause, OSError) and cause.errno in _STORAGE_ERRNOS:
            result.update(
                error_code="insufficient_storage",
                repair_hint="释放目标卷的可用空间。保留候选发行并按迁移准备记录恢复。",
            )
        elif getattr(cause, "error_code", None) == "publication_sync_failed":
            result.update(
                error_code=cause.error_code, repair_hint=cause.repair_hint, **cause.fields,
            )
        return result
    return {"operation": "migrate", "codex_config_changed": False, **result}


def verify_install(install_root: Path) -> dict[str, Any]:
    install_root = install_root.expanduser().absolute()
    root_is_link = install_root.is_symlink() or install_root.is_junction()
    if not root_is_link:
        try:
            install_root = install_root.resolve()
        except RuntimeError:
            root_is_link = True
    manager_launcher = install_root / "launch_active.py"
    launch = install_root / "launch.py"
    layout = "portable_release"
    trusted_manager = _trusted_manager_link(launch) if not root_is_link and launch.is_symlink() else None
    if trusted_manager is not None:
        launch = trusted_manager[0]
        layout = "registered_manager_symlink"
    if not root_is_link and not (launch.exists() or launch.is_symlink()) and (
        manager_launcher.is_file() or manager_launcher.is_symlink() or manager_launcher.is_junction()
    ):
        launch = manager_launcher
        layout = "manager"
    unsafe = (
        root_is_link
        or launch.is_symlink()
        or launch.is_junction()
        or (
            (install_root / "launch.py").is_symlink()
            and trusted_manager is None
        )
    )
    if unsafe or not launch.is_file():
        return {
            "schema_version": "chem.compute.codex_install_verify.v1",
            "operation": "verify",
            "status": "needs_attention" if unsafe else "missing_install",
            "install_root": str(install_root),
            "integrity_verified": False,
            "source_integrity_verified": False,
            "source_integrity_status": "not_checked",
            "manifest_integrity_verified": False,
            "installed_integrity_verified": False,
            "runtime_handshake_verified": False,
            "runtime_handshake_status": "not_checked",
            "error_code": "installed_launcher_unsafe" if unsafe else "installed_launcher_missing",
            "repair_hint": (
                "使用安装目录和启动器的实际路径。"
                if unsafe else "使用当前仓库的 tools/codex_install.py install 创建安装副本。"
            ),
            "error": "unsafe installation path" if unsafe else "launch.py not found",
        }
    try:
        if layout == "portable_release":
            with launch.open(encoding="utf-8", errors="replace") as stream:
                if stream.readline().rstrip() == "# chem.compute.portable-manager-entry.v1":
                    layout = "registered_manager"
        launcher_args = [str(launch), "--verify-install"]
        if trusted_manager is not None:
            # Run the checked template without reopening the linked launcher as code.
            launcher_args = [
                "-c",
                "import sys\n__file__ = sys.argv[1]\n"
                "sys.argv = sys.argv[1:]\n" + trusted_manager[1],
                *launcher_args,
            ]
        result = subprocess.run(
            [sys.executable, "-I", *launcher_args],
            cwd=install_root,
            capture_output=True,
            text=True,
            check=False,
            timeout=120,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        timed_out = isinstance(exc, subprocess.TimeoutExpired)
        return {
            "schema_version": "chem.compute.codex_install_verify.v1",
            "operation": "verify",
            "status": "needs_attention",
            "install_root": str(install_root),
            "integrity_verified": False,
            "source_integrity_verified": False,
            "source_integrity_status": "not_checked",
            "manifest_integrity_verified": False,
            "installed_integrity_verified": False,
            "runtime_handshake_verified": False,
            "runtime_handshake_status": "not_checked",
            "error_code": "verification_timeout" if timed_out else "verification_launch_failed",
            "repair_hint": (
                "检查安装副本的依赖和本机负载后重试 verify。"
                if timed_out
                else "检查 Python 解释器和安装目录权限后重试 verify。"
            ),
            "error": {
                "type": type(exc).__name__,
                "message": "verification timed out" if timed_out else "verification process could not start",
            },
            "codex_config_changed": False,
        }

    launcher: dict[str, Any] | None = None
    output_error = None
    if result.stdout.strip():
        try:
            decoded = json.loads(result.stdout)
            if isinstance(decoded, dict):
                launcher = decoded
            else:
                output_error = "verification_output_invalid"
        except json.JSONDecodeError:
            output_error = "verification_output_invalid"
    else:
        output_error = "verification_output_missing"

    if trusted_manager is not None:
        binding = trusted_manager[2]
        if _trusted_manager_link(install_root / "launch.py") != trusted_manager or (
            result.returncode == 0
            and (
                launcher is None
                or launcher.get("release_root") != binding["release"]
                or launcher.get("release_id") != binding["release_id"]
                or launcher.get("manifest_sha256") != binding["manifest_sha256"]
                or launcher.get("installed_integrity_verified") is not True
            )
        ):
            output_error = "manager_registered_binding_changed"
            launcher = None

    if (
        layout == "portable_release" and launcher and launcher.get("status") == "ok"
        and "release_root" in launcher and launcher["release_root"] != str(install_root)
    ):
        output_error = "verification_release_mismatch"
        launcher = None

    launcher_ok = bool(launcher and launcher.get("status") == "ok" and not launcher.get("error_code"))
    count = launcher.get("verified_files") if launcher else None
    legacy_installed_integrity = launcher_ok and type(count) is int and count > 0
    manifest_verified = launcher.get("manifest_integrity_verified") if launcher else None
    if manifest_verified is None and legacy_installed_integrity:
        manifest_verified = True
    installed_verified = launcher.get("installed_integrity_verified") if launcher else None
    if installed_verified is None and legacy_installed_integrity:
        installed_verified = True
    manifest_verified = manifest_verified is True
    installed_verified = installed_verified is True
    integrity_verified = manifest_verified and installed_verified
    imports_verified = launcher.get("runtime_imports_verified") if launcher else None
    if imports_verified is None and legacy_installed_integrity:
        imports_verified = True
    status = (
        "verified"
        if result.returncode == 0 and launcher_ok and integrity_verified and imports_verified is True
        else "needs_attention"
    )
    payload: dict[str, Any] = {
        "schema_version": "chem.compute.codex_install_verify.v1",
        "operation": "verify",
        "status": status,
        "install_root": str(install_root),
        "binding_layout": layout,
        "launcher_path": str(launch),
        "returncode": result.returncode,
        "integrity_verified": integrity_verified,
        "source_integrity_verified": False,
        "source_integrity_status": "not_checked",
        "manifest_integrity_verified": manifest_verified,
        "installed_integrity_verified": installed_verified,
        "runtime_imports_verified": imports_verified is True,
        "runtime_handshake_verified": False,
        "runtime_handshake_status": "not_checked",
        "error_code": None if status == "verified" else (
            output_error or (launcher or {}).get("error_code") or "verification_failed"
        ),
        "repair_hint": None
        if status == "verified"
        else "检查安装清单、文件哈希和运行依赖; 需要确认 Codex 握手时运行 portable_install_smoke.py.",
        "codex_config_changed": False,
    }
    if trusted_manager is not None:
        payload["registered_manager_root"] = str(launch.parent)
        payload["registered_launcher_path"] = str(install_root / "launch.py")
    if payload["error_code"] in {
        "manifest_launcher_release_mismatch", "portable_release_unavailable", "verification_release_mismatch",
        "manager_launcher_release_mismatch", "manager_active_binding_invalid", "manager_registered_binding_changed",
    }:
        payload["repair_hint"] = (
            "核对当前入口与发行目录。升级完成后在新进程验证。若发行标识不同请从可信源重新安装。"
        )
    if launcher and isinstance(launcher.get("repair_hint"), str):
        payload["repair_hint"] = launcher["repair_hint"]
    if payload["error_code"] == "manager_release_manifest_mismatch":
        payload["repair_hint"] = (
            "当前发行清单与 manager 绑定的 SHA-256 不符。可以恢复已核验的原发行。"
            "也可将可信发行安装到独立目录后启用。"
        )
    if launcher and payload["error_code"] in {"runtime_dependency_missing", "runtime_dependency_import_failed"}:
        name = launcher.get("missing_dependency") or launcher.get("dependency")
        payload.update(
            dependency=name,
            repair_hint="用该发行实际绑定的 Python 检查锁定核心依赖。缺失或导入失败修复后重新运行 verify。",
        )
        if name == "psycopg_pool":
            payload["dependency_distribution"] = "psycopg-pool"
    if launcher is not None:
        payload["launcher"] = launcher
        if launcher.get("affected_file"):
            payload["affected_file"] = launcher["affected_file"]
    elif result.stdout.strip():
        payload["stdout"] = result.stdout.strip()
    if result.stderr.strip():
        payload["stderr"] = result.stderr.strip()
    return payload


def _emit(payload: dict[str, Any], as_json: bool) -> None:
    if as_json:
        print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))
        return
    print(f"状态: {payload.get('status', 'unknown')}")
    if payload.get("source_root"):
        print(f"源码目录: {payload['source_root']}")
    if payload.get("install_root"):
        print(f"安装目录: {payload['install_root']}")
    python = payload.get("python")
    if isinstance(python, dict):
        print(
            f"Python: {python.get('version')} ({'可用' if python.get('supported') else '不满足要求'})"
        )
    missing = payload.get("missing_python_dependencies") or []
    if missing:
        print("需要用户处理的 Python 库: " + ", ".join(missing))
    for action in payload.get("next_actions", []):
        if action.get("command"):
            print(f"提示命令 (不会自动执行): {action['command']}")
    if payload.get("error"):
        print(f"错误: {payload['error']}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="operation", required=True)

    check = subparsers.add_parser("check", help="检查 Python 和当前项目依赖")
    check.add_argument("--source-root", type=Path, default=ROOT)
    check.add_argument("--json", action="store_true", dest="as_json")

    install = subparsers.add_parser("install", help="安装当前项目的独立运行副本")
    install.add_argument("--install-root", type=Path, required=True)
    install.add_argument("--source-root", type=Path, default=ROOT)
    install.add_argument("--managed", action="store_true", help="本机 releases/<版本> 共用项目 Skill, 切换后清理空闲旧版")
    install.add_argument(
        "--overwrite",
        action="store_true",
        help="仅覆盖已有的 Chem Compute manifest 安装目录, 并在失败时恢复",
    )
    install.add_argument("--json", action="store_true", dest="as_json")

    verify = subparsers.add_parser("verify", help="验证已安装副本的完整性和运行依赖")
    verify.add_argument("--install-root", type=Path, required=True)
    verify.add_argument("--json", action="store_true", dest="as_json")

    recover = subparsers.add_parser("recover", help="从显式备份恢复缺失的安装目录")
    recover.add_argument("--install-root", type=Path, required=True)
    recover.add_argument("--backup", type=Path, required=True)
    recover.add_argument("--json", action="store_true", dest="as_json")

    migrate = subparsers.add_parser("migrate", help="保留注册路径和运行中会话并切换到独立发行目录")
    migrate.add_argument("--install-root", type=Path, required=True)
    migrate.add_argument("--manager-root", type=Path, required=True)
    migrate.add_argument("--releases-root", type=Path, required=True)
    migrate.add_argument("--json", action="store_true", dest="as_json")

    arguments = parser.parse_args(argv)
    if arguments.operation == "check":
        payload = build_check_report(arguments.source_root)
    elif arguments.operation == "install":
        payload = install_project(
            arguments.install_root,
            arguments.source_root,
            overwrite=arguments.overwrite,
            managed=arguments.managed,
        )
    elif arguments.operation == "recover":
        payload = recover_install(arguments.install_root, arguments.backup)
    elif arguments.operation == "migrate":
        payload = migrate_install(arguments.install_root, arguments.manager_root, arguments.releases_root)
    else:
        payload = verify_install(arguments.install_root)
    _emit(payload, arguments.as_json)
    return 0 if payload["status"] in {
        "ready", "installed", "verified", "recovered", "migrated", "already_migrated",
    } else 2


if __name__ == "__main__":
    raise SystemExit(main())
