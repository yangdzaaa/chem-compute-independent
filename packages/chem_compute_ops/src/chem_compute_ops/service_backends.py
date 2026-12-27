"""Machine service connections and per-project choices, shared by CLI and MCP."""

from __future__ import annotations

import hashlib
import json
import os
import socket
import tempfile
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, cast, overload
from urllib.parse import urlsplit

from chem_compute_core.durable_state import (
    DurableStateKey,
    DurableStateRecord,
    DurableStateWriteRequest,
)
from chem_compute_core.file_lock import project_file_lock
from chem_compute_core.service_backends import ProjectServices, ServiceConnection
from pydantic import ValidationError

from chem_compute_ops.sqlite_durable_state_store import SqliteDurableStateStore


def digest(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")
        ).encode()
    ).hexdigest()


def file_digest(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


class ServiceRuntime:
    def __init__(self, project_root: str | Path, *, config_path: str | Path | None = None) -> None:
        self.project = Path(project_root).expanduser().resolve(strict=True)
        if not self.project.is_dir():
            raise ValueError("project_root_requires_directory")
        self.project_id = hashlib.sha256(str(self.project).encode()).hexdigest()
        self.config_path = Path(
            config_path
            or os.environ.get("CHEM_COMPUTE_SERVICES_CONFIG")
            or Path.home() / ".config/chem-compute/services.json"
        ).expanduser()
        self.catalog = self._load_catalog()
        configured = os.environ.get("CHEM_COMPUTE_EVIDENCE_ROOT")
        self.root = Path(configured).expanduser().resolve() if configured else None
        if self.root and (self.root == self.project or self.root.is_relative_to(self.project)):
            raise ValueError("service_state_requires_external_evidence_root")
        self.directory = self.root / "services" / self.project_id if self.root else None
        self.database = self.directory / "state.sqlite3" if self.directory else None

    def _load_catalog(self) -> dict[str, Any]:
        if not self.config_path.is_file():
            return {}
        catalog: dict[str, Any] = json.loads(self.config_path.read_text(encoding="utf-8"))
        if catalog.get("schema_version") != "chem_compute.local_services.v1":
            raise ValueError("unsupported_service_configuration_version")
        return catalog

    @overload
    def store(self, *, write: Literal[True]) -> SqliteDurableStateStore: ...

    @overload
    def store(self, *, write: Literal[False] = False) -> SqliteDurableStateStore | None: ...

    def store(self, *, write: bool = False) -> SqliteDurableStateStore | None:
        if self.database is None:
            if write:
                raise ValueError("CHEM_COMPUTE_EVIDENCE_ROOT_required")
            return None
        if not write and not self.database.exists():
            return None
        return SqliteDurableStateStore(database_path=self.database, read_only=not write)

    def read(self, scope: str, key: str) -> DurableStateRecord | None:
        store = self.store()
        return store.read(DurableStateKey(scope=scope, entity_id=key)) if store else None

    def save(
        self, scope: str, key: str, payload: dict[str, Any], *,
        expected_revision: int | None = None, binding: DurableStateWriteRequest | None = None,
    ) -> int:
        store = self.store(write=True)
        identity = DurableStateKey(scope=scope, entity_id=key)
        if expected_revision is None:
            current = store.read(identity)
            expected_revision = current.revision if current else 0
        receipt = store.compare_and_set(
            DurableStateWriteRequest(
                key=identity,
                schema_ref="chem_compute.services.v1",
                payload=payload,
                expected_revision=expected_revision,
                recorded_at=datetime.now(UTC),
            ),
            binding=binding,
        )
        if receipt.status.value == "conflict":
            raise ValueError("service_state_changed_concurrently")
        return receipt.current_revision

    def settings(self) -> ProjectServices:
        record = self.read("service_settings", "current")
        return ProjectServices.model_validate(record.payload) if record else ProjectServices()

    def configure(
        self, patch: dict[str, Any], *, expected_revision: int | None = None,
        switch_id: str | None = None,
    ) -> dict[str, Any]:
        # Validate malformed requests before creating even the first lock file.
        ProjectServices.model_validate(patch)
        if self.database is None:
            raise ValueError("CHEM_COMPUTE_EVIDENCE_ROOT_required")
        self.database.parent.mkdir(parents=True, exist_ok=True)
        with project_file_lock(self.database):
            current = self.read("service_settings", "current")
            revision = current.revision if current else 0
            base = current.payload if current else {}
            selected = ProjectServices.model_validate({**base, **patch})
            payload = selected.model_dump(mode="json")
            if expected_revision is not None and revision != expected_revision:
                # Identical settings alone do not prove which plan switched them.
                owner = self.read("service_switch", switch_id) if switch_id else None
                if (
                    base == payload and revision == expected_revision + 1
                    and (switch_id is None or (owner and owner.payload == {
                        "revision": revision, "settings_sha256": digest(payload),
                    }))
                ):
                    return {"status": "ok", "revision": revision, "settings": payload}
                raise ValueError("service_state_changed_concurrently")
            self.profile_fingerprints(selected)
            binding = None
            if switch_id and base != payload:
                binding = DurableStateWriteRequest(
                    key=DurableStateKey(scope="service_switch", entity_id=switch_id),
                    schema_ref="chem_compute.services.v1", expected_revision=0,
                    payload={"revision": revision + 1, "settings_sha256": digest(payload)},
                    recorded_at=datetime.now(UTC),
                )
            revision = self.save(
                "service_settings", "current", payload, expected_revision=revision, binding=binding,
            )
            return {"status": "ok", "revision": revision, "settings": payload}

    def _connection_digest(self, connection: ServiceConnection) -> str:
        config = connection.model_dump(exclude={"timeout_seconds"})
        config["credentials_file"] = connection.credentials_file or self.catalog.get("credentials_file")
        return digest(config)

    def profile_fingerprints(self, selected: ProjectServices, *, preview: bool = False) -> dict[str, str | None]:
        """Pin destinations by reference, without reading credentials or contacting services."""
        result: dict[str, str | None] = {}
        for service, used in (
            ("minio", selected.artifacts != "local"),
            ("qdrant", selected.retrieval != "local"),
            ("redis", selected.cache == "redis"),
        ):
            if used:
                profile = getattr(selected, service + "_profile")
                key = service + ":" + profile
                if preview and not self._profile_entry(service, profile):
                    result[key] = None
                else:
                    result[key] = self._connection_digest(self.connection(service, profile))
        return result

    def connect(self, service: str, supplied: dict[str, Any], *, profile: str = "default") -> dict[str, Any]:
        if service not in {"minio", "qdrant", "redis"} or not profile.strip():
            raise ValueError("invalid_service_or_profile_name")
        connection = ServiceConnection.model_validate(supplied)
        self._validate_scheme(service, connection)
        self.config_path.parent.mkdir(parents=True, exist_ok=True)
        with project_file_lock(self.config_path):
            catalog = self._load_catalog() or {"schema_version": "chem_compute.local_services.v1"}
            group = (
                catalog.setdefault("services", {}) if profile == "default"
                else catalog.setdefault("profiles", {}).setdefault(profile, {})
            )
            group[service] = connection.model_dump(mode="json")
            descriptor, name = tempfile.mkstemp(dir=self.config_path.parent, prefix=".services-")
            try:
                with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
                    json.dump(catalog, handle, ensure_ascii=False, indent=2)
                    handle.write("\n")
                os.replace(name, self.config_path)
            finally:
                Path(name).unlink(missing_ok=True)
            self.catalog = catalog
        return {
            "status": "ok",
            "config_path": str(self.config_path),
            "service": service,
            "profile": profile,
            "connection": connection.model_dump(mode="json"),
            "project_settings_changed": False,
        }

    def _profile_entry(self, service: str, profile: str) -> Any:
        if profile == "default":
            return self.catalog.get("services", {}).get(service)
        return self.catalog.get("profiles", {}).get(profile, {}).get(service)

    def connection(self, service: str, profile: str = "default") -> ServiceConnection:
        item = self._profile_entry(service, profile)
        if not item:
            raise ValueError("service_profile_not_configured:" + service + ":" + profile)
        result = ServiceConnection.model_validate(item)
        self._validate_scheme(service, result)
        return result

    @staticmethod
    def _validate_scheme(service: str, result: ServiceConnection) -> None:
        parsed = urlsplit(result.endpoint)
        if (service == "redis") != (parsed.scheme in {"redis", "rediss"}):
            raise ValueError("service_endpoint_scheme_mismatch")

    def verified_use(self, service: str, profile: str, operation: str, ref: str) -> None:
        connection = self.connection(service, profile)
        self.save(
            "service_feature",
            service + ":" + profile,
            {
                "endpoint": connection.endpoint,
                "connection_sha256": self._connection_digest(connection),
                "operation": operation,
                "reference": ref,
                "recorded_at": datetime.now(UTC).isoformat(),
            },
        )

    def credentials(self, connection: ServiceConnection) -> dict[str, Any]:
        value = connection.credentials_file or self.catalog.get("credentials_file")
        if not value:
            return {}
        path = Path(value).expanduser()
        if not path.is_absolute():
            path = self.config_path.parent / path
        if os.name != "nt" and path.stat().st_mode & 0o077:
            raise ValueError("service_credentials_file_requires_private_permissions")
        return cast(dict[str, Any], json.loads(path.read_text(encoding="utf-8")))

    def s3(self, profile: str = "default") -> Any:
        import boto3  # type: ignore[import-untyped]
        from botocore.config import Config  # type: ignore[import-untyped]

        connection = self.connection("minio", profile)
        credentials = self.credentials(connection)
        if not credentials.get("minio_user") or not credentials.get("minio_password"):
            raise ValueError("minio_credentials_not_configured")
        return boto3.client(
            "s3",
            endpoint_url=connection.endpoint,
            aws_access_key_id=credentials["minio_user"],
            aws_secret_access_key=credentials["minio_password"],
            region_name=connection.region,
            config=Config(
                connect_timeout=connection.timeout_seconds,
                read_timeout=connection.timeout_seconds,
                retries={"max_attempts": 1},
                s3={"addressing_style": "path"},
            ),
        )

    def qdrant(self, profile: str = "default") -> closing[Any]:
        from qdrant_client import QdrantClient

        connection = self.connection("qdrant", profile)
        return closing(
            QdrantClient(
                url=connection.endpoint,
                timeout=connection.timeout_seconds,
                api_key=self.credentials(connection).get("qdrant_api_key"),
                check_compatibility=False,
            )
        )

    def redis(self, profile: str = "default") -> Any:
        import redis

        connection = self.connection("redis", profile)
        return redis.Redis.from_url(
            connection.endpoint,
            decode_responses=True,
            password=self.credentials(connection).get("redis_password"),
            socket_timeout=connection.timeout_seconds,
            socket_connect_timeout=connection.timeout_seconds,
        )

    def status(self, *, probe: bool = False) -> dict[str, Any]:
        current = self.read("service_settings", "current")
        settings = ProjectServices.model_validate(current.payload) if current else ProjectServices()
        result: dict[str, Any] = {
            "status": "ok",
            "project_root": str(self.project),
            "config_path": str(self.config_path),
            "config_exists": self.config_path.is_file(),
            "revision": current.revision if current else 0,
            "settings": settings.model_dump(mode="json"),
            "services": {},
        }
        for name in ("minio", "qdrant", "redis"):
            used = {
                "minio": settings.artifacts != "local",
                "qdrant": settings.retrieval != "local",
                "redis": settings.cache != "off",
            }[name]
            item: dict[str, Any] = {
                "configured": False,
                "running": None,
                "authenticated": None,
                "feature_verified": False,
                "selected_by_project": used,
            }
            result["services"][name] = item
            try:
                connection = self.connection(name, getattr(settings, name + "_profile"))
                item.update(configured=True, endpoint=connection.endpoint)
                feature = self.read(
                    "service_feature", name + ":" + getattr(settings, name + "_profile")
                )
                if feature and feature.payload.get("connection_sha256") == self._connection_digest(connection):
                    item.update(
                        feature_verified=True,
                        feature_evidence=feature.payload,
                        feature_scope="last_successful_operation_only",
                    )
                if not probe:
                    continue
                parsed = urlsplit(connection.endpoint)
                port = parsed.port or (
                    6379 if name == "redis" else 443 if parsed.scheme == "https" else 80
                )
                with socket.create_connection(
                    (parsed.hostname, port), timeout=connection.timeout_seconds
                ):
                    item["running"] = True
                if name == "minio":
                    client = self.s3(settings.minio_profile)
                    try:
                        client.list_buckets()
                    finally:
                        client.close()
                elif name == "qdrant":
                    with self.qdrant(settings.qdrant_profile) as client:
                        client.get_collections()
                else:
                    with self.redis(settings.redis_profile) as client:
                        client.ping()
                item["authenticated"] = True
            except Exception as exc:
                item["error_type"] = type(exc).__name__
                if probe and item["configured"]:
                    item["authenticated"] = False
                    if item["running"] is None:
                        item["running"] = False
        return result


def service_action(action: str, arguments: dict[str, Any]) -> dict[str, Any]:
    """One implementation for installed MCP and CLI; exceptions never expose credentials."""
    try:
        runtime = ServiceRuntime(
            arguments["project_root"], config_path=arguments.get("config_path")
        )
        if action == "status":
            return runtime.status(probe=arguments.get("probe", False))
        if action == "configure":
            return runtime.configure(
                arguments["settings"], expected_revision=arguments.get("expected_revision")
            )
        if action == "connect":
            return runtime.connect(
                arguments["service"],
                arguments["connection"],
                profile=arguments.get("profile", "default"),
            )
        if action.startswith("file-"):
            from chem_compute_ops.service_files import file_action

            return file_action(runtime, action[5:], arguments)
        if action.startswith("search-"):
            from chem_compute_ops.service_search import search_action

            return search_action(runtime, action[7:], arguments)
        if action.startswith("migration-"):
            from chem_compute_ops.service_migration import migration_action

            return migration_action(runtime, action[10:], arguments)
        raise ValueError("unknown_service_action")
    except ValidationError as exc:
        return {
            "status": "error",
            "error": "invalid_service_request",
            "fields": [
                {"path": ".".join(str(part) for part in row["loc"]), "reason": row["type"]}
                for row in exc.errors(include_input=False, include_context=False)
            ],
        }
    except Exception as exc:
        # SDK exception bodies may contain URL/userinfo, request headers, or secrets.
        # Return stable application error codes, not third-party exception strings.
        code = (
            str(exc)
            if isinstance(exc, ValueError) and str(exc).replace("_", "").isalnum()
            else type(exc).__name__
        )
        return {"status": "error", "error": code, "error_type": type(exc).__name__}
