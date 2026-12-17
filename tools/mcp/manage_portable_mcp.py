"""Verify and activate immutable local releases, preserving a rollback pointer."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import stat
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from functools import cache, wraps
from pathlib import Path
from typing import Any

MANIFEST_SCHEMA = "chem.compute.portable-install.v1"
ERROR_SCHEMA = "chem.compute.portable_manager_error.v1"
MANAGED_RELEASE_MARKER = ".chem-compute-managed-release"
LOCK_OPEN_FLAGS = os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0)


class ManagerFailure(ValueError):
    def __init__(
        self,
        error_code: str,
        repair_hint: str,
        *,
        status: str = "failed",
        fields: dict[str, Any] | None = None,
        message: str | None = None,
    ) -> None:
        super().__init__(message or error_code)
        self.error_code = error_code
        self.repair_hint = repair_hint
        self.status = status
        self.fields = fields or {}


def _error_payload(operation: str, failure: ManagerFailure) -> dict[str, Any]:
    return {
        "schema_version": ERROR_SCHEMA,
        "operation": operation,
        "status": failure.status,
        "error_code": failure.error_code,
        "error": failure.error_code,
        "repair_hint": failure.repair_hint,
        **failure.fields,
    }


def _manager_failure(error_code: str, repair_hint: str, **fields: Any) -> ManagerFailure:
    return ManagerFailure(error_code, repair_hint, fields=fields)


def _load_manifest(manifest_path: Path, release_label: str) -> dict[str, Any]:
    try:
        if manifest_path.is_symlink() or manifest_path.is_junction():
            raise _manager_failure(
                "manifest_unsafe_path",
                "重新安装 release, 使用发行目录内的常规清单文件。",
                release=release_label,
                release_path_redacted=True,
            )
        raw = manifest_path.read_text(encoding="utf-8")
    except FileNotFoundError as exc:
        raise _manager_failure(
            "manifest_missing",
            "重新安装该 release, 或将 --release 指向包含 install-manifest.json 的目录.",
            release=release_label,
            release_path_redacted=True,
        ) from exc
    except PermissionError as exc:
        raise _manager_failure(
            "permission_denied",
            "检查当前用户对 release 目录和 install-manifest.json 的读取权限。",
            release=release_label,
            release_path_redacted=True,
        ) from exc
    except OSError as exc:
        raise _manager_failure(
            "manifest_read_failed",
            "检查 release 路径和文件系统状态后重试 diagnose。",
            release=release_label,
            release_path_redacted=True,
        ) from exc
    except UnicodeError as exc:
        raise _manager_failure(
            "manifest_invalid_encoding",
            "使用 UTF-8 编码重新生成 install-manifest.json。",
            release=release_label,
            release_path_redacted=True,
        ) from exc

    try:
        manifest = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise _manager_failure(
            "manifest_invalid_json",
            "从可信安装源重新生成 install-manifest.json; 不要手工修补哈希清单.",
            release=release_label,
            release_path_redacted=True,
        ) from exc
    if not isinstance(manifest, dict):
        raise _manager_failure(
            "manifest_invalid_shape",
            "重新安装该 release, 使 install-manifest.json 使用受支持的对象格式.",
            release=release_label,
            release_path_redacted=True,
        )
    if "schema_version" not in manifest:
        legacy_files = manifest.get("files")
        if not isinstance(legacy_files, dict) or not legacy_files or "launch.py" not in legacy_files:
            raise _manager_failure(
                "manifest_invalid_file_manifest",
                "重新安装该 release; 其 file manifest 必须包含 launch.py 和文件哈希.",
                status="invalid",
                failures=["invalid_file_manifest"],
                release=release_label,
                release_path_redacted=True,
            )
        raise _manager_failure(
            "manifest_schema_version_missing",
            "重新安装该 release, 生成包含受支持 schema_version 的清单.",
            release=release_label,
            release_path_redacted=True,
        )
    if manifest.get("schema_version") != MANIFEST_SCHEMA:
        raise _manager_failure(
            "manifest_schema_version_unsupported",
            "使用当前安装器重新生成 portable-install.v1 release。",
            release=release_label,
            release_path_redacted=True,
        )
    for field in ("source_commit", "source_tree_dirty", "files"):
        if field not in manifest:
            raise _manager_failure(
                f"manifest_{field}_missing",
                "使用当前安装器重新生成包含完整来源字段的 install-manifest.json。",
                field=field,
                release=release_label,
                release_path_redacted=True,
            )
    if manifest["source_commit"] is not None and not isinstance(
        manifest["source_commit"], str
    ):
        raise _manager_failure(
            "manifest_source_commit_invalid",
            "重新生成来源信息格式正确的 release manifest。",
            field="source_commit",
            release=release_label,
            release_path_redacted=True,
        )
    if manifest["source_tree_dirty"] is not None and not isinstance(
        manifest["source_tree_dirty"], bool
    ):
        raise _manager_failure(
            "manifest_source_tree_dirty_invalid",
            "重新生成来源信息格式正确的 release manifest。",
            field="source_tree_dirty",
            release=release_label,
            release_path_redacted=True,
        )
    files = manifest["files"]
    if not isinstance(files, dict) or not files or "launch.py" not in files:
        raise _manager_failure(
            "manifest_invalid_file_manifest",
            "重新安装该 release; 其 file manifest 必须包含 launch.py 和文件哈希.",
            status="invalid",
            failures=["invalid_file_manifest"],
            release=release_label,
            release_path_redacted=True,
        )
    return manifest


def diagnose(release: Path, python: Path) -> dict[str, Any]:
    release_input = release.expanduser()
    try:
        release = release_input.resolve(strict=True)
    except FileNotFoundError:
        return _error_payload(
            "diagnose",
            _manager_failure(
                "release_not_found",
                "检查 --release 路径, 或先使用 tools/mcp/install_portable_mcp.py 安装副本.",
                release=release_input.name,
                release_path_redacted=True,
            ),
        )
    except PermissionError:
        return _error_payload(
            "diagnose",
            _manager_failure(
                "permission_denied",
                "检查当前用户对 release 路径的读取和执行权限。",
                release=release_input.name,
                release_path_redacted=True,
            ),
        )
    except OSError:
        return _error_payload(
            "diagnose",
            _manager_failure(
                "release_path_unavailable",
                "检查 --release 路径和本机文件系统状态。",
                release=release_input.name,
                release_path_redacted=True,
            ),
        )
    if not release.is_dir():
        return _error_payload(
            "diagnose",
            _manager_failure(
                "release_not_directory",
                "将 --release 指向安装器创建的 release 目录。",
                release=release.name,
                release_path_redacted=True,
            ),
        )

    try:
        manifest = _load_manifest(release / "install-manifest.json", release.name)
    except ManagerFailure as failure:
        return _error_payload("diagnose", failure)

    @cache
    def safe_parent(path: Path) -> bool:
        return path.resolve(strict=True) == path

    files = manifest["files"]
    # Current launchers verify the complete inventory after we verify their own bytes.
    # Legacy launchers still use the full independent manager check.
    guarded = manifest.get("runtime_guard") == "sqlite-shared-v1"
    candidates = [("launch.py", files["launch.py"])] if guarded else files.items()
    failures = []
    for relative, expected in candidates:
        if not isinstance(relative, str) or not relative or not isinstance(expected, dict):
            return _error_payload(
                "diagnose",
                _manager_failure(
                    "manifest_invalid_file_manifest",
                    "重新安装该 release; file manifest 条目格式无效.",
                    status="invalid",
                    failures=["invalid_file_manifest"],
                    release=release.name,
                    release_path_redacted=True,
                ),
            )
        path = release / relative
        try:
            safe = (
                path.is_relative_to(release)
                and path.relative_to(release).as_posix() == relative
                and ".." not in path.parts
                and stat.S_ISREG(path.lstat().st_mode)
                and safe_parent(path.parent)
            )
            matches = False
            if safe:
                with path.open("rb") as stream:
                    size = os.fstat(stream.fileno()).st_size
                    matches = size == expected.get("bytes", size) and (
                        hashlib.file_digest(stream, "sha256").hexdigest() == expected.get("sha256")
                    )
        except PermissionError:
            return _error_payload(
                "diagnose",
                _manager_failure(
                    "permission_denied",
                    "检查当前用户对 release 文件的读取权限。",
                    release=release.name,
                    release_path_redacted=True,
                ),
            )
        except (OSError, RuntimeError, ValueError):
            matches = False
        if not matches:
            failures.append(relative)
    if failures:
        return _error_payload(
            "diagnose",
            ManagerFailure(
                "installed_file_integrity_failed",
                "从可信安装源重新安装该 release, 并保留当前副本以便恢复或审查.",
                status="invalid",
                fields={
                    "failures": failures,
                    "release": release.name,
                    "release_path_redacted": True,
                },
            ),
        )

    try:
        probe = subprocess.run(
            [str(python), "-I", str(release / "launch.py"), "--verify-install"],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return _error_payload(
            "diagnose",
            _manager_failure(
                "release_verification_timeout",
                "检查 Python 依赖和本机负载后重试 diagnose。",
                release=release.name,
                release_path_redacted=True,
            ),
        )
    except PermissionError:
        return _error_payload(
            "diagnose",
            _manager_failure(
                "permission_denied",
                "检查 Python 解释器和 release 文件的执行权限。",
                release=release.name,
                release_path_redacted=True,
            ),
        )
    except OSError:
        return _error_payload(
            "diagnose",
            _manager_failure(
                "release_verification_launch_failed",
                "检查 --python 解释器路径和 release 的执行权限。",
                release=release.name,
                release_path_redacted=True,
            ),
        )

    probe_payload: dict[str, Any] = {}
    try:
        decoded = json.loads(probe.stdout) if probe.stdout.strip() else None
        if isinstance(decoded, dict):
            probe_payload = decoded
    except json.JSONDecodeError:
        pass
    launcher_integrity = probe_payload.get("installed_integrity_verified")
    binding_ok = not guarded or (
        probe_payload.get("release_id") == manifest.get("release_id")
        and probe_payload.get("verified_files") == len(files)
        and probe_payload.get("source_commit") == manifest["source_commit"]
        and probe_payload.get("source_tree_dirty") == manifest["source_tree_dirty"]
    )
    successful = (
        probe.returncode == 0 and probe_payload.get("status") == "ok"
        and launcher_integrity is not False and binding_ok
    )
    error_code = probe_payload.get("error_code") or (
        "release_verification_failed" if probe.returncode else "release_verification_identity_mismatch"
    )
    if successful:
        repair_hint = None
    elif error_code in {"installed_file_integrity_failed", "installed_file_not_in_manifest",
                        "manifest_launcher_release_mismatch", "release_verification_identity_mismatch"}:
        repair_hint = "从可信源创建新的发行目录并验证。检查 affected_file 或 probe_output。"
    else:
        repair_hint = "检查发行目录、运行依赖和升级状态。用 portable_install_smoke.py 验证 MCP 握手。"
    return {
        "schema_version": "chem.compute.portable_manager_diagnose.v1",
        "status": "ok" if successful else "invalid",
        "error_code": None if successful else error_code,
        "repair_hint": repair_hint,
        **({"affected_file": probe_payload["affected_file"]} if probe_payload.get("affected_file") else {}),
        "release": str(release),
        "python": str(python),
        "source_commit": manifest["source_commit"],
        "source_tree_dirty": manifest["source_tree_dirty"],
        "verified_files": probe_payload.get("verified_files", 0) if guarded else len(files),
        "probe_exit_code": probe.returncode,
        "probe_output": probe_payload,
        "probe_error": None if successful else "release verification process failed",
        "source_integrity_verified": False,
        "source_integrity_status": "not_checked",
        "manifest_integrity_verified": probe_payload.get("manifest_integrity_verified", True) is True,
        "installed_integrity_verified": (
            launcher_integrity is True if guarded else launcher_integrity is not False
        ),
        "runtime_handshake_verified": False,
        "runtime_handshake_status": "not_checked",
    }


def state_path(root: Path) -> Path:
    if root.is_symlink() or root.is_junction() or not root.is_absolute():
        raise ValueError("manager_root_must_be_absolute_non_symlink")
    if any((parent / "docs" / "ARCHITECTURE_MAP.md").is_file() for parent in [root, *root.parents]):
        raise ValueError("manager_root_must_be_outside_source_repository")
    root.mkdir(parents=True, exist_ok=True)
    path = root / "active-release.json"
    if path.is_symlink() or (root / "launch_active.py").is_symlink():
        raise ValueError("manager_pointer_or_launcher_symlink")
    return path


@contextmanager
def _transition_lock(lock: Path):
    if lock.is_symlink() or lock.is_junction() or (lock.exists() and not lock.is_file()):
        raise _manager_failure("activation_lock_unsafe", "检查保留的锁路径后重试。")
    with os.fdopen(os.open(lock, LOCK_OPEN_FLAGS, 0o600), "r+b") as stream:
        try:
            if sys.platform == "win32":
                import msvcrt

                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise _manager_failure(
                "activation_in_progress", "等当前 activate/rollback 完成后重试。"
            ) from exc
        except OSError as exc:
            if sys.platform != "win32" or exc.errno != 13:
                raise
            raise _manager_failure(
                "activation_in_progress", "等当前 activate/rollback 完成后重试。"
            ) from exc
        yield


def serialized_activation(handler):
    @wraps(handler)
    def call(root: Path, *args, **kwargs):
        path = state_path(root)
        with _transition_lock(path.parent / ".activation.lock"):
            legacy = path.parent / ".activation-lock"
            owner = legacy / "portable-manager-v2"
            # The OS lock excludes current managers. Keep the legacy directory
            # during the transition so older manage.py cannot publish concurrently.
            try:
                legacy.mkdir()
            except FileExistsError as exc:
                if (
                    legacy.is_symlink() or legacy.is_junction() or not legacy.is_dir()
                    or list(legacy.iterdir()) != [owner]
                    or owner.is_symlink() or not owner.is_file()
                    or owner.read_bytes() != b"chem.compute.manager.os-lock.v1\n"
                ):
                    raise _manager_failure(
                        "activation_legacy_lock_present",
                        "确认旧版 manager 已退出。保留锁目录备份后重试。",
                    ) from exc
            try:
                owner.write_bytes(b"chem.compute.manager.os-lock.v1\n")
                return handler(root, *args, **kwargs)
            finally:
                owner.unlink(missing_ok=True)
                legacy.rmdir()

    return call


def _read_state(path: Path, *, missing_ok: bool = False) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        if missing_ok:
            return {}
        raise _manager_failure(
            "active_release_missing",
            "先使用 activate 建立有效的 active-release.json, 再执行 rollback.",
        ) from exc
    except PermissionError as exc:
        raise _manager_failure(
            "permission_denied",
            "检查当前用户对 manager root 和 active-release.json 的读取权限。",
        ) from exc
    except (OSError, UnicodeError) as exc:
        raise _manager_failure(
            "active_state_read_failed",
            "检查 manager root 文件系统状态后重试。",
        ) from exc
    except json.JSONDecodeError as exc:
        raise _manager_failure(
            "active_state_invalid_json",
            "备份损坏的 active-release.json, 并从已知有效的 release 重新 activate.",
        ) from exc
    if not isinstance(payload, dict):
        raise _manager_failure(
            "active_state_invalid_shape",
            "备份当前状态, 并使用 activate 重建 active-release.json.",
        )
    return payload


def _success_state(state: dict[str, Any]) -> dict[str, Any]:
    return {**state, "status": "ok", "error_code": None, "repair_hint": None}


@serialized_activation
def activate(root: Path, release: Path, python: Path) -> dict:
    return _activate(root, release, python)


def _replace_text(path: Path, text: str, *, prefix: str) -> None:
    fd, name = tempfile.mkstemp(prefix=prefix, dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


def _activate(root: Path, release: Path, python: Path, *, expected_binding: dict | None = None) -> dict:
    path = state_path(root)
    if release.resolve() == root.resolve() or root.resolve().is_relative_to(release.resolve()):
        raise ValueError("active_release_contains_manager")
    verification = diagnose(release, python)
    if verification["status"] != "ok":
        raise ManagerFailure(
            verification.get("error_code") or "release_verification_failed",
            "先按 diagnose 返回的 repair_hint 修复 release, 再执行 activate.",
            status="invalid" if verification["status"] == "invalid" else "failed",
            fields={
                "verification_error_code": verification.get("error_code"),
                "release": verification.get("release", Path(release).name),
                "release_path_redacted": True,
            },
            message="release_verification_failed",
        )
    previous = _read_state(path, missing_ok=True)
    current = {"release": verification["release"], "python": str(python.absolute())}
    probe = verification.get("probe_output", {})
    for key in ("release_id", "manifest_sha256"):
        if value := probe.get(key):
            current[key] = value
    if expected_binding and any(
        expected_binding.get(key) not in (None, current.get(key))
        for key in ("release_id", "manifest_sha256")
    ):
        raise _manager_failure(
            "rollback_release_identity_mismatch",
            "核对原发行标识和清单。恢复已知的上一发行后重试。",
        )
    current_before = previous.get("current") or {}
    if not isinstance(current_before, dict):
        raise _manager_failure(
            "active_state_invalid_shape", "保留当前状态文件并复核已知发行目录。"
        )
    same_target = all(current_before.get(field) == current[field] for field in ("release", "python"))
    if same_target and any(
        current_before.get(key) not in (None, current.get(key))
        for key in ("release_id", "manifest_sha256")
    ):
        raise _manager_failure(
            "active_release_identity_mismatch",
            "当前发行目录的内容已更换。使用独立发行目录重新启用。",
        )
    launcher = root / "launch_active.py"
    launcher_header = """from pathlib import Path
import json, os, sys
root=Path(__file__).resolve().parent
state=json.loads((root/"active-release.json").read_text(encoding="utf-8"))["current"]
python=Path(state["python"])
launch=Path(state["release"])/"launch.py"
"""
    legacy_source = launcher_header + 'os.execv(str(python),[str(python),"-I",str(launch),*sys.argv[1:]])\n'
    legacy_windows = launcher_header + (
        'import subprocess\n'
        'args = [str(python), "-I", str(launch), *sys.argv[1:]]\n'
        'raise SystemExit(subprocess.run(args, check=False).returncode)\n'
    )
    source = """from pathlib import Path
import json, os, sys
root = Path(__file__).resolve().parent
try:
    state = json.loads((root / "active-release.json").read_bytes())["current"]
    python = Path(state["python"])
    release = Path(state["release"])
    launch = release / "launch.py"
    if not python.is_absolute() or not release.is_absolute() or not launch.is_file():
        raise ValueError("missing active release or interpreter")
except (OSError, ValueError, TypeError, KeyError):
    if sys.argv[1:] == ["--verify-install"]:
        print(json.dumps({"status": "failed", "error_code": "manager_active_binding_invalid"}))
    else:
        print("manager_active_binding_invalid: diagnose the intended release and activate it", file=sys.stderr)
    raise SystemExit(2) from None
"""
    prior_identity = """if release_id := state.get("release_id"):
    os.environ["CHEM_COMPUTE_EXPECTED_RELEASE_ID"] = release_id
else:
    os.environ.pop("CHEM_COMPUTE_EXPECTED_RELEASE_ID", None)
"""
    identity = """for field, key in (("release_id", "CHEM_COMPUTE_EXPECTED_RELEASE_ID"),
                   ("manifest_sha256", "CHEM_COMPUTE_EXPECTED_MANIFEST_SHA256")):
    value = state.get(field)
    if isinstance(value, str) and value:
        os.environ[key] = value
    else:
        os.environ.pop(key, None)
"""
    argv = 'args = [str(python), "-I", str(launch), *sys.argv[1:]]\n'
    posix_tail = 'os.execv(str(python), args)\n'
    windows_tail = 'import subprocess\nraise SystemExit(subprocess.run(args, check=False).returncode)\n'
    prior = (source + prior_identity + argv + posix_tail, source + prior_identity + argv + windows_tail)
    source += identity + argv
    posix_source, windows_source = source + posix_tail, source + windows_tail
    source = windows_source if os.name == "nt" else posix_source
    if not launcher.exists():
        _replace_text(launcher, source, prefix=".launcher-")
    else:
        installed_source = launcher.read_text(encoding="utf-8")
        if installed_source != source:
            if installed_source not in {legacy_source, legacy_windows, posix_source, windows_source, *prior}:
                raise _manager_failure(
                    "active_launcher_modified",
                    "恢复 manager launch_active.py, 或使用新的隔离 manager root.",
                )
            _replace_text(launcher, source, prefix=".launcher-")

    release_root = Path(verification["release"])
    if "source_commit" in verification:
        with _transition_lock(release_root.with_name(f".{release_root.name}.install-lock")):
            manifest_path = release_root / "install-manifest.json"
            manifest = _load_manifest(manifest_path, release_root.name)
            digest = current.get("manifest_sha256")
            if (
                current.get("release_id", manifest.get("release_id")) != manifest.get("release_id")
                or (digest and digest != hashlib.sha256(manifest_path.read_bytes()).hexdigest())
            ):
                raise _manager_failure(
                    "active_release_changed_during_verification",
                    "发行目录在验证期间变化。核对路径后重新执行 activate。",
                )
            pin_release(release_root)
    if previous.get("current") == current:
        return _success_state(previous)
    state = {
        "version": "chem.compute.active-release.v1",
        "current": current,
        "previous": previous.get("previous") if same_target else previous.get("current"),
    }
    _replace_text(path, json.dumps(state, indent=2), prefix=".activate-")
    return _success_state(state)


def pin_release(release: Path) -> None:
    marker = release / MANAGED_RELEASE_MARKER
    if marker.is_symlink():
        raise ValueError("managed_release_marker_unsafe")
    if not marker.exists():
        _replace_text(marker, "chem.compute.managed-release.v1\n", prefix=".release-marker-")


@serialized_activation
def rollback(root: Path) -> dict:
    path = state_path(root)
    state = _read_state(path)
    previous = state.get("previous")
    if not previous:
        raise _manager_failure(
            "previous_release_missing",
            "先 activate 另一个有效 release, 或检查 active-release.json 的 previous 指针.",
        )
    if not isinstance(previous, dict) or not previous.get("release") or not previous.get("python"):
        raise _manager_failure(
            "previous_release_invalid",
            "检查 active-release.json 的 previous.release 和 previous.python 字段。",
        )
    return _activate(
        root, Path(previous["release"]), Path(previous["python"]),
        expected_binding=previous,
    )


def _unexpected_os_failure(operation: str, exc: OSError) -> dict[str, Any]:
    code = "permission_denied" if isinstance(exc, PermissionError) else "filesystem_operation_failed"
    hint = (
        "检查当前用户对 manager root、release 和 Python 解释器的读写权限。"
        if code == "permission_denied"
        else "检查 manager root 和 release 的文件系统状态后重试。"
    )
    return _error_payload(operation, ManagerFailure(code, hint))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["diagnose", "activate", "rollback"])
    parser.add_argument("--manager-root", type=Path)
    parser.add_argument("--release", type=Path)
    parser.add_argument("--python", type=Path, default=Path(sys.executable))
    args = parser.parse_args(argv)
    operation = args.action

    if operation == "diagnose" and not args.release:
        result = _error_payload(
            operation,
            ManagerFailure(
                "release_argument_required",
                "为 diagnose 提供 --release 安装副本目录。",
            ),
        )
    elif operation == "activate" and not args.manager_root:
        result = _error_payload(
            operation,
            ManagerFailure("manager_root_argument_required", "为 activate 提供 --manager-root。"),
        )
    elif operation == "activate" and not args.release:
        result = _error_payload(
            operation,
            ManagerFailure("release_argument_required", "为 activate 提供 --release 安装副本目录。"),
        )
    elif operation == "rollback" and not args.manager_root:
        result = _error_payload(
            operation,
            ManagerFailure("manager_root_argument_required", "为 rollback 提供 --manager-root。"),
        )
    else:
        try:
            if operation == "diagnose":
                result = diagnose(args.release, args.python)
            elif operation == "activate":
                result = activate(args.manager_root, args.release, args.python)
            else:
                result = rollback(args.manager_root)
        except ManagerFailure as failure:
            result = _error_payload(operation, failure)
        except subprocess.TimeoutExpired:
            result = _error_payload(
                operation,
                ManagerFailure(
                    "release_verification_timeout",
                    "检查 Python 依赖和本机负载后重试; 未完成的 release 没有被切换为 active.",
                ),
            )
        except OSError as exc:
            result = _unexpected_os_failure(operation, exc)
        except ValueError as exc:
            code_map = {
                "manager_root_must_be_absolute_non_symlink": "invalid_manager_root",
                "manager_root_must_be_outside_source_repository": "manager_root_inside_source_repository",
                "manager_pointer_or_launcher_symlink": "manager_pointer_symlink",
                "manager_pointer_symlink": "manager_pointer_symlink",
            }
            code = code_map.get(str(exc), "operation_invalid_input")
            result = _error_payload(
                operation,
                ManagerFailure(
                    code,
                    "检查 manager root 和 release 参数; 不要覆盖源码仓库或符号链接路径.",
                ),
            )

    print(json.dumps(result, indent=2, ensure_ascii=False, sort_keys=True))
    return 0 if result.get("status") == "ok" else 2


if __name__ == "__main__":
    raise SystemExit(main())
