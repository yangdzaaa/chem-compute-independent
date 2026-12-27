from __future__ import annotations

import json
import os
from collections.abc import Callable
from contextlib import suppress
from hashlib import sha256
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING or __package__:
    from .structure_review_runtime_deployment_contracts import _require_sha256
else:
    from structure_review_runtime_deployment_contracts import _require_sha256


class InstallationStateError(RuntimeError):
    pass


def write_new_file(path: Path, content: bytes) -> None:
    """Exclusive output for the standalone preflight (before package imports)."""
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    created = os.fstat(descriptor)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        if not os.path.samestat(path.lstat(), created):
            raise FileExistsError("deployment output replaced during publication")
    except BaseException:
        with suppress(FileNotFoundError):
            if os.path.samestat(path.lstat(), created):
                path.unlink()
        raise


def write_update_archive(
    root: Path, files: dict[str, bytes], write_file: Callable[[Path, bytes], None]
) -> None:
    """Only roll back paths created by this archive attempt that still match."""
    root.mkdir(parents=True, exist_ok=False)
    directory = root.lstat()
    created: list[tuple[Path, os.stat_result, bytes]] = []
    try:
        for name, data in files.items():
            path = root / name
            write_file(path, data)
            created.append((path, path.lstat(), data))
        if any(
            not os.path.samestat(path.lstat(), identity) or path.read_bytes() != data
            for path, identity, data in created
        ):
            raise FileExistsError("installation record changed during archive")
    except BaseException:
        for path, identity, data in reversed(created):
            with suppress(OSError):
                if os.path.samestat(path.lstat(), identity) and path.read_bytes() == data:
                    path.unlink()
        with suppress(OSError):
            if os.path.samestat(root.lstat(), directory):
                root.rmdir()
        raise


class IndependentInstallationPlan(Protocol):
    installation_root: Path
    existing_install_manifest_sha256: str | None
    existing_identity_record_sha256: str | None
    existing_runtime_config_sha256: str | None
    existing_runtime_manifest_binding_sha256: str | None
    allow_runtime_manifest_rebinding: bool


def inspect_independent_installation(root: Path) -> dict[str, str] | None:
    root = root.resolve(strict=False)
    manifest_path = root / "install-manifest.json"
    identity_path = root / "identity" / "structure-review-ed25519.json"
    runtime_config_path = root / "config" / "structure-review-runtime.json"
    required_directories = (root / "packages", root / "tools")
    required_files = (manifest_path, identity_path, runtime_config_path)
    if not all(path.is_dir() for path in required_directories) or not all(
        path.is_file() for path in required_files
    ):
        return None
    try:
        if any(
            path.resolve(strict=True) != path for path in (*required_directories, *required_files)
        ):
            return None
        manifest_bytes = manifest_path.read_bytes()
        config_bytes = runtime_config_path.read_bytes()
        manifest = json.loads(manifest_bytes.decode("utf-8"))
        runtime_config = json.loads(config_bytes.decode("utf-8"))
        identity_digest = sha256(identity_path.read_bytes()).hexdigest()
    except (OSError, UnicodeError, json.JSONDecodeError):
        return None
    if not isinstance(manifest, dict) or manifest.get("schema_version") != (
        "chem_compute_mcp.independent_install_manifest.v1"
    ):
        return None
    if not isinstance(runtime_config, dict):
        return None
    runtime_settings = runtime_config.get("settings")
    if not isinstance(runtime_settings, dict):
        return None
    runtime_manifest_binding = runtime_settings.get("install_manifest_sha256")
    if not isinstance(runtime_manifest_binding, str):
        return None
    try:
        runtime_manifest_binding_sha256 = _require_sha256(runtime_manifest_binding)
    except ValueError:
        return None
    return {
        "install_manifest_sha256": sha256(manifest_bytes).hexdigest(),
        "identity_record_sha256": identity_digest,
        "runtime_config_sha256": sha256(config_bytes).hexdigest(),
        "runtime_manifest_binding_sha256": runtime_manifest_binding_sha256,
    }


def verify_independent_installation_bindings(
    plan: IndependentInstallationPlan,
) -> dict[str, str]:
    observation = inspect_independent_installation(plan.installation_root)
    if observation is None:
        raise InstallationStateError("independent installation is invalid")
    bindings = (
        (
            observation["install_manifest_sha256"],
            plan.existing_install_manifest_sha256,
            "install manifest",
        ),
        (
            observation["identity_record_sha256"],
            plan.existing_identity_record_sha256,
            "identity record",
        ),
        (
            observation["runtime_config_sha256"],
            plan.existing_runtime_config_sha256,
            "runtime config",
        ),
    )
    for actual, expected, label in bindings:
        if actual != expected:
            raise InstallationStateError(f"existing {label} hash mismatch")
    actual_manifest_sha256 = observation["install_manifest_sha256"]
    runtime_manifest_binding_sha256 = observation["runtime_manifest_binding_sha256"]
    if runtime_manifest_binding_sha256 != actual_manifest_sha256:
        if not plan.allow_runtime_manifest_rebinding:
            raise InstallationStateError("existing runtime manifest binding mismatch")
        if runtime_manifest_binding_sha256 != (plan.existing_runtime_manifest_binding_sha256):
            raise InstallationStateError("existing runtime manifest binding hash mismatch")
    elif plan.allow_runtime_manifest_rebinding:
        raise InstallationStateError("runtime manifest rebinding is not required")
    return observation


def is_legacy_bridge_installation(installation_root: Path) -> bool:
    if not installation_root.is_dir():
        return False
    required_legacy_paths = (
        installation_root / "chem_mcp_server.py",
        installation_root / "chem_mcp_shared.py",
        installation_root / "servers",
    )
    independent_or_persistent_paths = (
        installation_root / "install-manifest.json",
        installation_root / "packages",
        installation_root / "tools",
        installation_root / "identity" / "structure-review-ed25519.json",
        installation_root / "config" / "structure-review-runtime.json",
    )
    return all(path.exists() for path in required_legacy_paths) and not any(
        path.exists() for path in independent_or_persistent_paths
    )


__all__ = [
    "InstallationStateError",
    "inspect_independent_installation",
    "is_legacy_bridge_installation",
    "verify_independent_installation_bindings",
]
