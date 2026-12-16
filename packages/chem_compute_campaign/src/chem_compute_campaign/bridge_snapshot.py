"""Immutable local replay snapshots. No shared mutable 'latest' pointer."""

import hashlib
import json
import os
import re
import stat
import tempfile
from pathlib import Path


def _encode(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()


def _digest(data):
    return hashlib.sha256(data).hexdigest()


class Snapshot:
    def __init__(self, task):
        root = Path(os.environ.get("CHEM_COMPUTE_EVIDENCE_ROOT", ""))
        if not root.is_absolute():
            raise ValueError("absolute_evidence_root_required")
        self.path = root.resolve() / "bridge-snapshots"
        self.path.mkdir(mode=0o700, exist_ok=True, parents=True)
        uid = os.geteuid() if hasattr(os, "geteuid") else None
        directory = self.path.lstat()
        if (
            not stat.S_ISDIR(directory.st_mode)
            or uid is None
            or directory.st_uid != uid
            or directory.st_mode & 0o077
        ):
            raise ValueError("private_snapshot_directory_required")
        refs = [task[k] for k in ("project_id", "source_ref", "batch_ref")]
        if not all(isinstance(v, str) and v.strip() for v in refs):
            raise ValueError("project_source_and_batch_required")
        project = Path(os.environ.get("CHEM_COMPUTE_PROJECT_ROOT") or Path.cwd()).resolve()
        self.scope = ["bridge.v10", uid, str(project), *refs, task.get("system_ref")]
        self.previous = None
        self.bytes_read = self.bytes_written = 0
        token = task.get("since_token")
        if token and re.fullmatch("[0-9a-f]{64}", token):
            path = self.path / (token + ".json")
            if path.is_file() and not path.is_symlink():
                with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW), "rb") as stream:
                    info = os.fstat(stream.fileno())
                    if not stat.S_ISREG(info.st_mode) or info.st_uid != uid or info.st_mode & 0o077:
                        raise ValueError("private_snapshot_file_required")
                    raw = stream.read()
                self.bytes_read = len(raw)
                if _digest(raw) == token:
                    data = json.loads(raw)
                    if data.get("scope") == self.scope:
                        self.previous = data["records"]
        self.records = {}

    def items(self, task):
        if "items" in task:
            if "changes" in task or "removed_ids" in task:
                raise ValueError("choose_full_or_delta_inputs")
            return task["items"]
        if self.previous is None:
            raise ValueError("baseline_unavailable_resend_full_items")
        changes = task["changes"]
        removed = task.get("removed_ids", [])
        if not isinstance(changes, list) or not isinstance(removed, list):
            raise ValueError("changes_and_removed_ids_must_be_lists")
        updates = {item["task_id"]: item for item in changes}
        if (
            len(updates) != len(changes)
            or len(set(removed)) != len(removed)
            or set(removed) & updates.keys()
            or not set(removed) <= self.previous.keys()
        ):
            raise ValueError("ambiguous_changes_or_unknown_removal")
        items = {k: v["item"] for k, v in self.previous.items() if k not in removed}
        items.update(updates)
        return list(items.values())

    def evaluate(self, item, bound, invoke, refresh):
        old = (self.previous or {}).get(item["task_id"])
        if (
            old
            and not refresh
            and old["result"]["status"] == "ok"
            and bound.get("_parent_digests", {}) == old["parents"]
            and (item is old["item"] or _encode(item) == _encode(old["item"]))
        ):
            return old["result"], True
        return invoke({"task": bound}), False

    def checkpoint_record(self, task_id):
        old = (self.previous or {}).get(task_id)
        if old is None:
            return None
        if old["result"]["status"] == "partial":
            followups = old["result"]["required_followups"]
            if len(followups) == 1 and "checkpoint" in followups[0]:
                return dict(
                    item=old["item"], parents=old["parents"], checkpoint=followups[0]["checkpoint"]
                )
        return old.get("saved_checkpoint")

    def resume_input(self, item, parents):
        old = self.checkpoint_record(item["task_id"])
        if old is None:
            raise ValueError("resume_requires_a_committed_checkpoint")
        if parents != old["parents"]:
            raise ValueError("resume_checkpoint_dependencies_changed")
        original = old["item"]["handoff"]
        handoff = item["handoff"]
        model = handoff.get("model")
        if (
            old["item"].keys() != item.keys()
            or any(old["item"][k] != item[k] for k in item if k != "handoff")
            or model not in {"fit_kinetics", "lattice_kmc"}
        ):
            raise ValueError("resume_item_identity_changed")
        ignored = (
            {"checkpoint", "max_forward_solves"}
            if model == "fit_kinetics"
            else {"checkpoint", "options"}
        )
        if "checkpoint" in handoff or (
            {k: v for k, v in original.items() if k not in ignored}
            != {k: v for k, v in handoff.items() if k not in ignored}
        ):
            raise ValueError("resume_checkpoint_document_changed")
        if model == "lattice_kmc" and (
            {k: v for k, v in original["options"].items() if k != "event_budget"}
            != {k: v for k, v in handoff["options"].items() if k != "event_budget"}
        ):
            raise ValueError("resume_checkpoint_options_changed")
        return dict(handoff, checkpoint=old["checkpoint"])

    def finish(self, rows, since):
        if (
            self.previous is not None
            and self.records.keys() == self.previous.keys()
            and all(
                row["item"] is self.previous[k]["item"]
                and row["result"] is self.previous[k]["result"]
                and row["parents"] == self.previous[k]["parents"]
                and row.get("saved_checkpoint") == self.previous[k].get("saved_checkpoint")
                for k, row in self.records.items()
            )
        ):
            return dict(
                rows=[], total=len(rows), removed_ids=[], snapshot_token=since, baseline="matched"
            )
        raw = _encode(
            dict(scope=self.scope, records={key: self.records[key] for key in sorted(self.records)})
        )
        token = _digest(raw)
        if token != since or self.previous is None:
            with tempfile.NamedTemporaryFile(dir=self.path, delete=False) as stream:
                temp = Path(stream.name)
                try:
                    stream.write(raw)
                    stream.flush()
                    os.fsync(stream.fileno())
                    stream.close()
                    os.replace(temp, self.path / (token + ".json"))
                    self.bytes_written = len(raw)
                finally:
                    temp.unlink(missing_ok=True)
        removed = []
        if self.previous is not None:
            removed = sorted(self.previous.keys() - self.records.keys())
            rows = [
                row
                for row in rows
                if self.records[row["task_id"]] != self.previous.get(row["task_id"])
            ]
        return dict(
            rows=rows,
            removed_ids=removed,
            total=len(self.records),
            snapshot_token=token,
            baseline="matched"
            if self.previous is not None
            else "unavailable"
            if since
            else "initial",
        )
