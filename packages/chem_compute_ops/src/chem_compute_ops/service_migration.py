"""Non-destructive backend migration: preview, resume, verify, activate, rollback."""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any

from chem_compute_core.service_backends import ProjectServices, SearchSnapshot

from chem_compute_ops.service_backends import ServiceRuntime, digest, file_digest
from chem_compute_ops.service_files import checked_receipt, project_path, put_file, verify_location
from chem_compute_ops.service_search import (
    install_snapshot,
    source_snapshot,
)


def inventory(source: Path, runtime: ServiceRuntime) -> list[dict[str, Any]]:
    paths = sorted(source.rglob("*")) if source.is_dir() else [source]
    return [
        {
            "source": path.relative_to(runtime.project).as_posix(),
            "sha256": file_digest(path),
            "size": path.stat().st_size,
        }
        for path in paths
        if path.is_file()
        and not path.is_symlink()
        and not any(part in {".git", ".venv", "node_modules"} for part in path.parts)
    ]


def public_migration(state: dict[str, Any]) -> dict[str, Any]:
    return {
        **{
            key: value
            for key, value in state.items()
            if key not in {"snapshot", "inventory", "completed", "target_profiles", "previous_profiles"}
        },
        "inventory": state["inventory"][:100],
        "inventory_count": len(state["inventory"]),
        "completed_count": len(state["completed"]),
        "preview_truncated": len(state["inventory"]) > 100,
    }


def migration_action(runtime: ServiceRuntime, action: str, arguments: dict[str, Any]) -> dict[str, Any]:
    if action == "plan":
        source = project_path(runtime, arguments["source"])
        kind = arguments.get("kind", "files")
        if kind not in {"files", "search"}:
            raise ValueError("unsupported_migration_kind")
        current = runtime.read("service_settings", "current")
        previous = ProjectServices.model_validate(current.payload) if current else ProjectServices()
        target = ProjectServices.model_validate({**previous.model_dump(), **arguments["settings"]})
        items = inventory(source, runtime)
        if not items:
            raise ValueError("migration_source_empty")
        state: dict[str, Any] = {
            "migration_id": "migration." + uuid.uuid4().hex,
            "phase": "planned",
            "kind": kind,
            "source": str(source),
            "format": arguments.get("format", "documents"),
            "inventory": items,
            "source_fingerprint": digest(items),
            "previous_settings": previous.model_dump(mode="json"),
            "previous_revision": current.revision if current else 0,
            "previous_profiles": runtime.profile_fingerprints(previous, preview=True),
            "target_profiles": runtime.profile_fingerprints(target, preview=True),
            "target_settings": target.model_dump(mode="json"),
            "completed": [],
            "source_preserved": True,
            "automatic_deletion": False,
        }
        if kind == "search" and state["format"] in {"sqlite", "jsonl"}:
            # Validate reusable vectors before any target write or API request.
            snapshot = source_snapshot(
                runtime, source, state["format"], target.model_dump()["embedding"]
            )
            state["snapshot"] = snapshot.model_dump(mode="json")
        runtime.save("service_migration", state["migration_id"], state, expected_revision=0)
        return {"status": "ok", **public_migration(state), "target_writes_performed": False}
    record = runtime.read("service_migration", arguments["migration_id"])
    if not record:
        raise ValueError("migration_not_found")
    state = record.payload
    if state["migration_id"] != arguments["migration_id"] or digest(state["inventory"]) != state["source_fingerprint"]:
        raise ValueError("migration_identity_mismatch")
    revision = record.revision

    def checkpoint() -> None:
        nonlocal revision
        revision = runtime.save(
            "service_migration", state["migration_id"], state, expected_revision=revision,
        )

    target = ProjectServices.model_validate(state["target_settings"])
    if action == "status":
        return {"status": "ok", **public_migration(state)}
    if (
        action in {"apply", "verify", "activate"}
        and runtime.profile_fingerprints(target) != state.get("target_profiles", {})
    ):
        raise ValueError("migration_connection_changed_replan_required")
    if action == "apply":
        if state["phase"] in {"active", "activating", "rolling_back", "rolled_back"}:
            raise ValueError("migration_already_activated_or_rolled_back")
        source = project_path(runtime, state["source"])
        if digest(inventory(source, runtime)) != state["source_fingerprint"]:
            raise ValueError("migration_source_changed_replan_required")
        if state["kind"] == "search" and state["format"] == "sqlite":
            # A WAL commit may leave the main database file byte-identical.
            # Compare the logical rows in one read transaction before staging.
            current_snapshot = source_snapshot(runtime, source, "sqlite", target.model_dump()["embedding"])
            if current_snapshot.model_dump(mode="json") != state["snapshot"]:
                raise ValueError("migration_source_changed_replan_required")
        state["phase"] = "copying"
        state.pop("failures", None)
        checkpoint()
        if state["kind"] == "files":
            for item in state["inventory"]:
                source = project_path(runtime, item["source"])
                # Repeating a completed item verifies/repairs the copy after interruption.
                result = put_file(runtime, source, target, expected_sha256=item["sha256"])
                if result["status"] != "ok":
                    state.update(phase="partial", failures=result["failures"])
                    checkpoint()
                    return {"status": "partial", **public_migration(state)}
                if item["source"] not in state["completed"]:
                    state["completed"].append(item["source"])
                    checkpoint()
        else:
            snapshot = (
                SearchSnapshot.model_validate(state["snapshot"])
                if state.get("snapshot")
                else source_snapshot(
                    runtime,
                    Path(state["source"]),
                    state["format"],
                    target.model_dump()["embedding"],
                )
            )
            state["snapshot"] = snapshot.model_dump(mode="json")
            result = install_snapshot(runtime, snapshot, target)
            target = target.model_copy(update={"index_id": result["index_id"]})
            state["target_settings"] = target.model_dump(mode="json")
            state["completed"] = [row.vector_id for row in snapshot.records]
        state["phase"] = "copied"
        checkpoint()
        return {"status": "ok", **public_migration(state), "activated": False}
    if action in {"verify", "activate"}:
        if state["phase"] not in {"copied", "verified", "activating", "active"}:
            raise ValueError("migration_not_ready_for_verification")
        verify_migration(runtime, state, target)
        if action == "activate":
            if state["phase"] == "active":
                current = runtime.read("service_settings", "current")
                if not current or current.revision != state["active_revision"] or current.payload != state["target_settings"]:
                    raise ValueError("service_state_changed_concurrently")
                return {"status": "ok", **public_migration(state)}
            state["phase"] = "activating"
            checkpoint()
            result = runtime.configure(
                target.model_dump(mode="json"), expected_revision=state["previous_revision"],
                switch_id=state["migration_id"] + ".activate",
            )
            state["active_revision"] = result["revision"]
            state["phase"] = "active"
        elif state["phase"] not in {"active", "activating"}:
            state["phase"] = "verified"
        checkpoint()
        return {"status": "ok", **public_migration(state)}
    if action == "rollback":
        if state["phase"] == "rolled_back":
            return {"status": "ok", **public_migration(state)}
        if state["phase"] not in {"active", "rolling_back"}:
            raise ValueError("only_active_migration_can_rollback")
        previous = ProjectServices.model_validate(state["previous_settings"])
        if runtime.profile_fingerprints(previous) != state.get("previous_profiles", {}):
            raise ValueError("migration_connection_changed_restore_previous_profile")
        state["phase"] = "rolling_back"
        checkpoint()
        runtime.configure(
            state["previous_settings"], expected_revision=state["active_revision"],
            switch_id=state["migration_id"] + ".rollback",
        )
        state["phase"] = "rolled_back"
        checkpoint()
        return {"status": "ok", **public_migration(state), "target_copies_retained": True}
    raise ValueError("unknown_migration_action")


def verify_migration(runtime: ServiceRuntime, state: dict[str, Any], target: ProjectServices) -> None:
    if state["kind"] == "files":
        expected = {"local", "minio"} if target.artifacts == "mirror" else {target.artifacts}
        minio = runtime.connection("minio", target.minio_profile) if "minio" in expected else None
        for item in state["inventory"]:
            record = runtime.read("service_file", "file." + item["sha256"])
            if record is None:
                raise ValueError("migration_file_receipt_missing")
            checked_receipt("file." + item["sha256"], record.payload)
            if item["source"] not in record.payload["sources"]:
                raise ValueError("migration_file_receipt_missing")
            locations = [
                location
                for location in record.payload["locations"]
                if location["backend"] in expected
                and (location["backend"] == "local" or (
                    minio is not None and location["profile"] == target.minio_profile
                    and location["endpoint"] == minio.endpoint and location["bucket"] == minio.bucket
                ))
            ]
            if {location["backend"] for location in locations} != expected:
                raise ValueError("migration_target_copy_missing")
            for location in locations:
                verify_location(runtime, location, item["sha256"])
    else:
        record = runtime.read("service_index", target.index_id) if target.index_id else None
        if (
            record is None or record.payload.get("index_id") != target.index_id
            or "index." + digest(record.payload["snapshot"]) != target.index_id
            or record.payload["snapshot"] != state["snapshot"]
        ):
            raise ValueError("migration_index_hash_mismatch")
        if target.retrieval != "local":
            from chem_compute_ops.service_search import verify_qdrant_snapshot

            verify_qdrant_snapshot(runtime, record.payload, profile=target.qdrant_profile)
