"""Opt-in reuse of derived electronic records under the existing evidence root."""

import hashlib
import json
import os
from pathlib import Path


class ElectronicCache:
    def __init__(self):
        from chem_compute_ops.project_field_store import ProjectFieldStore

        self.publish = ProjectFieldStore._write_cache
        root = os.getenv("CHEM_COMPUTE_EVIDENCE_ROOT")
        if not root or not Path(root).is_absolute():
            raise ValueError("persistent_cache_requires_evidence_root")
        self.directory = Path(root) / "electronic-observations"
        if self.directory.is_symlink():
            raise ValueError("invalid_evidence_directory")
        self.directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.hits = 0

    def get(self, key, compute):
        digest = hashlib.sha256(
            json.dumps(["electronic.v1", key], sort_keys=True).encode()
        ).hexdigest()
        path = self.directory / (digest + ".json")
        if path.is_symlink():
            raise ValueError("invalid_cache_file")
        if path.is_file():
            try:
                record = json.loads(path.read_bytes())
                raw = record["json"]
                if (
                    record["key"] == digest
                    and record["sha256"] == hashlib.sha256(raw.encode()).hexdigest()
                ):
                    self.hits += 1
                    return raw
            except (KeyError, ValueError, TypeError, AttributeError):
                pass
        raw = compute()
        self.publish(
            path, {"key": digest, "sha256": hashlib.sha256(raw.encode()).hexdigest(), "json": raw}
        )
        return raw
