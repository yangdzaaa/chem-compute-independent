"""Opt-in reuse of derived electronic records under the existing evidence root."""

import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path
from stat import S_ISLNK, S_ISREG
from threading import Lock


def cache_file_version(st):
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns


@lru_cache(maxsize=128)
def read_small_cache(path, digest, version):
    return read_cache_file(path, digest, version)


def read_cache_file(path, digest, version):
    try:
        with path.open("rb") as stream:
            if cache_file_version(os.fstat(stream.fileno())) != version:
                return None
            record = json.load(stream)
            if cache_file_version(os.fstat(stream.fileno())) != version:
                return None
        raw = record["json"]
        if record["key"] == digest and record["sha256"] == hashlib.sha256(raw.encode()).hexdigest():
            return raw
    except (AttributeError, FileNotFoundError, KeyError, TypeError, ValueError, RecursionError):
        pass
    return None


class ElectronicCache:
    def __init__(self):
        from chem_compute_ops._file_lock import project_file_lock
        from chem_compute_ops.project_field_store import ProjectFieldStore

        self.publish = ProjectFieldStore._write_cache
        self.lock = project_file_lock
        root = os.getenv("CHEM_COMPUTE_EVIDENCE_ROOT")
        if not root or not Path(root).is_absolute():
            raise ValueError("persistent_cache_requires_evidence_root")
        self.directory = Path(root) / "electronic-observations"
        if self.directory.is_symlink():
            raise ValueError("invalid_evidence_directory")
        self.directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.hits = 0
        self._counter_lock = Lock()

    def get(self, key, compute, *, count=True):
        digest = self.key_digest(key)
        path = self.directory / (digest + ".json")
        raw = self.read(path, digest, count=count)
        if raw is not None:
            return raw
        with self.lock(path):
            raw = self.read(path, digest, count=count)
            if raw is None:
                raw = compute()
                self.publish(
                    path,
                    {"key": digest, "sha256": hashlib.sha256(raw.encode()).hexdigest(), "json": raw},
                )
            return raw

    @staticmethod
    def key_digest(key):
        return hashlib.sha256(json.dumps(["electronic.v1", key], sort_keys=True).encode()).hexdigest()

    def selections(self, key, requested, compute):
        """Reuse independent DOS selections without reparsing their ions."""
        lock = self.directory / self.key_digest(key)
        with self.lock(lock):
            source_digest = self.key_digest([key, "source"])
            source_path = self.directory / (source_digest + ".json")
            source = self.read(source_path, source_digest, count=False)
            entries = [(self.key_digest([key, item]), item) for item in requested]
            merged = {}
            missing = []
            for digest, item in entries:
                path = self.directory / (digest + ".json")
                raw = self.read(path, digest, count=False)
                if raw is None:
                    missing.append((digest, item))
                else:
                    merged[digest] = json.loads(raw)
            to_read = missing or (entries[:1] if source is None else [])
            if to_read:
                observed, by_selection = compute([item for _, item in to_read])
                if source is None:
                    source = json.dumps(observed, allow_nan=False)
                    self.publish(source_path, {
                        "key": source_digest, "sha256": hashlib.sha256(source.encode()).hexdigest(), "json": source,
                    })
                for digest, item in to_read:
                    rows = by_selection[item["site"], item["orbital"]]
                    raw = json.dumps(rows, allow_nan=False)
                    self.publish(self.directory / (digest + ".json"), {
                        "key": digest, "sha256": hashlib.sha256(raw.encode()).hexdigest(), "json": raw,
                    })
                    merged[digest] = rows
            return json.loads(source), [row for digest, _ in entries for row in merged[digest]]

    def read(self, path, digest, *, count=True):
        try:
            st = path.lstat()
        except FileNotFoundError:
            return None
        if S_ISLNK(st.st_mode):
            raise ValueError("invalid_cache_file")
        if not S_ISREG(st.st_mode):
            return None
        reader = read_small_cache if st.st_size <= 65536 else read_cache_file
        raw = reader(path, digest, cache_file_version(st))
        if raw is not None and count:
            with self._counter_lock:
                self.hits += 1
        return raw
