"""Immutable local replay snapshots. No shared mutable 'latest' pointer."""

import hashlib
import json
import os
import re
import stat
import tempfile
from collections import defaultdict
from pathlib import Path


def _encode(value, *, sort_keys=False):
    return json.dumps(
        value, ensure_ascii=False, allow_nan=False, separators=(",", ":"), sort_keys=sort_keys
    ).encode()


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def _recorded_md_paths(record):
    handoff = record["item"].get("handoff")
    md = handoff.get("md_analysis") if isinstance(handoff, dict) else None
    if not isinstance(md, dict):
        return ()
    outputs = record["result"]["required_followups"]
    source = (outputs[0].get("md_source") or {}) if outputs else {}
    if source.get("input_identity_checked"):
        return sorted(source["input_sha256"])
    groups = md.get("replica_paths", [])
    paths = {md["topology"]} if isinstance(md.get("topology"), str) else set()
    for group in [md.get("paths"), *(groups if isinstance(groups, list) else [])]:
        if isinstance(group, list):
            paths.update(path for path in group if isinstance(path, str))
    return sorted(paths)


class Snapshot:
    def __init__(self, task, *, index_only=False):
        root = Path(os.environ.get("CHEM_COMPUTE_EVIDENCE_ROOT", ""))
        if not root.is_absolute():
            raise ValueError("absolute_evidence_root_required")
        self.path = root.resolve() / "bridge-snapshots"
        self.path.mkdir(mode=0o700, exist_ok=True, parents=True)
        uid = os.geteuid() if hasattr(os, "geteuid") else None
        self._check_directory(self.path, uid)
        self.shards = self.path / "records"
        self.shards.mkdir(mode=0o700, exist_ok=True)
        self._check_directory(self.shards, uid)
        refs = [task[k] for k in ("project_id", "source_ref", "batch_ref")]
        if not all(isinstance(v, str) and v.strip() for v in refs):
            raise ValueError("project_source_and_batch_required")
        project = Path(os.environ.get("CHEM_COMPUTE_PROJECT_ROOT") or Path.cwd()).resolve()
        self.scope = ["bridge.v16", uid, str(project), *refs, task.get("system_ref")]
        self.scope_digest = _digest(_encode(self.scope))
        self.previous = None
        self.unavailable_ids = set()
        self._verified_shards = set()
        self.bytes_read = self.bytes_written = 0
        self.token = task.get("since_token")
        self.manifest = self._read_manifest(self.token)
        self.records = {}
        if self.manifest is not None and not index_only:
            self.load_previous()

    def load_previous(self):
        if self.manifest is not None:
            self.previous = self._load_records(self.manifest["rows"], recover=True)
            self.unavailable_ids = self.manifest["rows"].keys() - self.previous.keys()

    def validate_unchanged(self):
        if self.manifest is None or self.manifest.get("requires_replay") is not False:
            return None
        for digest in self.manifest["shards"].values():
            raw = self._read(digest, directory=self.shards)
            if raw is None or _digest(raw) != digest:
                return None
        count = len(self.manifest["rows"])
        return dict(
            status="ok",
            rows=[],
            total=count,
            removed_ids=[],
            snapshot_token=self.token,
            baseline="matched",
            snapshot_io=dict(read_bytes=self.bytes_read, written_bytes=0),
            failed=0,
            pending=0,
            solver_invocations=0,
            recomputed=0,
            reused=count,
            details={},
            can_promote_to_success=False,
        )

    def _read_manifest(self, token):
        raw = self._read(token)
        if raw is not None and _digest(raw) == token:
            manifest = json.loads(raw)
            if manifest.get("scope") == self.scope:
                return manifest
        return None

    @staticmethod
    def _check_directory(path, uid):
        directory = path.lstat()
        if (
            not stat.S_ISDIR(directory.st_mode)
            or uid is None
            or directory.st_uid != uid
            or directory.st_mode & 0o077
        ):
            raise ValueError("private_snapshot_directory_required")

    @staticmethod
    def _shard_id(key):
        return _digest(key.encode())[0]

    def _read(self, token, *, directory=None):
        if not isinstance(token, str) or not re.fullmatch("[0-9a-f]{64}", token):
            return None
        path = (directory or self.path) / (token + ".json")
        if not path.is_file() or path.is_symlink():
            return None
        try:
            fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        except FileNotFoundError:
            return None
        with os.fdopen(fd, "rb") as stream:
            info = os.fstat(stream.fileno())
            if (
                not stat.S_ISREG(info.st_mode)
                or info.st_uid != self.scope[1]
                or info.st_mode & 0o077
            ):
                raise ValueError("private_snapshot_file_required")
            raw = stream.read()
        self.bytes_read += len(raw)
        return raw

    def _load_records(self, keys, manifest=None, *, recover=False):
        manifest = self.manifest if manifest is None else manifest
        if manifest is None:
            return None
        keys = set(keys)
        records = {}
        for shard in sorted({self._shard_id(key) for key in keys}):
            digest = manifest["shards"].get(shard)
            raw = self._read(digest, directory=self.shards)
            if raw is None or _digest(raw) != digest:
                if recover:
                    continue
                return None
            chunk = json.loads(raw)
            if chunk["scope"] != self.scope_digest or chunk["id"] != shard:
                if recover:
                    continue
                return None
            self._verified_shards.add(digest)
            records.update(
                (key, dict(record, summary=manifest["rows"][key]))
                for key, record in chunk["records"].items()
                if key in keys
            )
        if not recover and not keys <= records.keys():
            return None
        return records

    def page(self, token, page, detail_ids):
        from bisect import bisect_right

        if self.manifest is None:
            raise ValueError("snapshot_page_requires_available_baseline")
        if isinstance(page, dict) and "inspect" in page:
            if set(page) != {"inspect"} or detail_ids:
                raise ValueError("snapshot_inspection_requires_one_projection")
            return self._inspect(token, page["inspect"])
        rows = self.manifest["rows"]
        if not isinstance(page, dict) or page.keys() - {
            "limit",
            "after",
            "compare_to_token",
            "unavailable_only",
            "cursor",
            "md_source_path",
        }:
            raise ValueError("invalid_snapshot_page")
        limit, after = page.get("limit", 100), page.get("after")
        view = dict(
            snapshot_token=token,
            comparison_token=page.get("compare_to_token"),
            unavailable_only=page.get("unavailable_only", False),
        )
        if type(limit) is not int or not 1 <= limit <= 500:
            raise ValueError("snapshot_page_limit_must_be_between_1_and_500")
        if (
            not isinstance(detail_ids, list)
            or any(not isinstance(key, str) for key in detail_ids)
            or len(detail_ids) > limit
            or len(detail_ids) != len(set(detail_ids))
            or not set(detail_ids) <= rows.keys()
        ):
            raise ValueError("snapshot_page_requires_known_bounded_detail_ids")
        delta = {}
        unavailable_only = page.get("unavailable_only", False)
        source_path = page.get("md_source_path")
        if "md_source_path" in page and (
            not isinstance(source_path, str) or not source_path or unavailable_only
        ):
            raise ValueError("snapshot_source_filter_requires_md_path_and_status_view")
        comparison = None
        if type(unavailable_only) is not bool or (
            unavailable_only and ("compare_to_token" in page or detail_ids)
        ):
            raise ValueError("snapshot_recovery_page_requires_summary_only")
        if unavailable_only:
            missing_shards = set()
            for shard, digest in self.manifest["shards"].items():
                raw = self._read(digest, directory=self.shards)
                if raw is None or _digest(raw) != digest:
                    missing_shards.add(shard)
            keys = sorted(key for key in rows if self._shard_id(key) in missing_shards)
            view["unavailable_shards"] = sorted(missing_shards)
            delta = dict(unavailable_only=True, matching_row_count=len(keys))
        elif "compare_to_token" in page:
            comparison_token = page["compare_to_token"]
            comparison = (
                self.manifest
                if comparison_token == token
                else self._read_manifest(comparison_token)
            )
            if comparison is None:
                raise ValueError("snapshot_change_page_requires_available_comparison")
            keys, removed = self._changed_keys(comparison)
            delta = dict(
                compare_to_token=page["compare_to_token"],
                removed_ids=[] if "cursor" in page else removed,
                matching_row_count=len(keys),
            )
        else:
            keys = sorted(rows)
        if source_path is not None:
            impacted = self._md_dependants(self.manifest, source_path)
            if comparison is not None:
                impacted |= self._md_dependants(comparison, source_path)
                delta["removed_ids"] = [key for key in delta["removed_ids"] if key in impacted]
            if not impacted:
                raise ValueError("snapshot_md_source_path_not_recorded")
            keys = [key for key in keys if key in impacted]
            view["md_source_path"] = source_path
            delta.update(md_source_path=source_path, matching_row_count=len(keys))
            if not set(detail_ids) <= impacted:
                raise ValueError("snapshot_detail_ids_outside_source_scope")
        if "cursor" in page:
            cursor = page["cursor"]
            if (
                "after" in page
                or not isinstance(cursor, dict)
                or cursor.keys() != view.keys() | {"after"}
                or any(cursor[key] != value for key, value in view.items())
                or not isinstance(cursor["after"], str)
            ):
                raise ValueError("snapshot_cursor_requires_original_tokens_and_view")
            after = cursor["after"]
        if after is not None and (not isinstance(after, str) or after not in rows):
            raise ValueError("snapshot_page_cursor_must_match_snapshot")
        if after is not None and after not in keys:
            raise ValueError("snapshot_page_cursor_must_match_change_set")
        start = bisect_right(keys, after) if after is not None else 0
        selected = keys[start : start + limit]
        next_after = selected[-1] if start + limit < len(keys) else None
        records = self._load_records(detail_ids)
        if records is None:
            raise ValueError("snapshot_page_detail_records_unavailable")
        return dict(
            status="ok",
            view="recorded_snapshot",
            snapshot_token=token,
            total=len(rows),
            **delta,
            rows=[rows[key] for key in selected],
            next_after=next_after,
            **({"next_cursor": dict(view, after=next_after)} if next_after else {}),
            details={key: records[key]["result"] for key in detail_ids},
            snapshot_io=dict(read_bytes=self.bytes_read, written_bytes=0),
            solver_invocations=0,
            can_promote_to_success=False,
        )

    def _inspect(self, token, request):
        from .bridge_md_elapsed import inspect_md_layer

        if (
            not isinstance(request, dict)
            or request.keys() - {"task_id", "input", "md_elapsed"}
            or not isinstance(request.get("task_id"), str)
            or request["task_id"] not in self.manifest["rows"]
            or type(request.get("input", False)) is not bool
        ):
            raise ValueError("snapshot_inspection_requires_known_task")
        key = request["task_id"]
        records = self._load_records([key])
        reply = dict(
            status="ok",
            view="recorded_inspection",
            snapshot_token=token,
            row=self.manifest["rows"][key],
            solver_invocations=0,
            snapshot_io=dict(read_bytes=self.bytes_read, written_bytes=0),
            can_promote_to_success=False,
        )
        if records is None:
            return dict(reply, detail_status="shard_unavailable")
        record = records[key]
        response = record["result"]
        reply.update(
            detail_status="available",
            caveats=response.get("caveats", []),
            parent_digests=record["parents"],
        )
        if request.get("input"):
            reply["input"] = record["item"]
        if "md_elapsed" in request:
            followups = response["required_followups"]
            result = followups[0] if followups else {}
            reply["md_elapsed"] = (
                inspect_md_layer(result, request["md_elapsed"])
                if result.get("md_source")
                else {"status": "missing_md_evidence"}
            )
        return reply

    @staticmethod
    def _md_dependants(manifest, path):
        queue = list(manifest["md_sources"].get(path, ()))
        visited = set(queue)
        children = manifest["children"]
        for key in queue:
            fresh = children.get(key, ())
            queue.extend(child for child in fresh if child not in visited)
            visited.update(fresh)
        return visited

    def _changed_keys(self, baseline):
        if baseline is self.manifest:
            return [], []
        current = self.manifest
        rows, prior = current["rows"], baseline["rows"]
        before, after = baseline["record_digests"], current["record_digests"]
        changes = (rows.keys() - prior.keys()) | {
            key for key in rows.keys() & prior.keys() if before[key] != after[key]
        }
        return sorted(changes), sorted(prior.keys() - rows.keys())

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
            or not set(removed) <= self.manifest["rows"].keys()
        ):
            raise ValueError("ambiguous_changes_or_unknown_removal")
        if self.unavailable_ids - updates.keys() - set(removed):
            raise ValueError("snapshot_shard_recovery_requires_missing_inputs")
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

    def finish(self, rows, since, *, requires_replay):
        if (
            self.previous is not None
            and not self.unavailable_ids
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
        groups = {}
        summaries = {}
        dirty = set()
        record_digests = {}
        children = defaultdict(list)
        md_sources = defaultdict(list)
        previous = self.previous or {}
        previous_digests = self.manifest["record_digests"] if self.manifest else {}
        for key in sorted(self.records):
            record = self.records[key]
            shard = self._shard_id(key)
            groups.setdefault(shard, {})[key] = record
            old = previous.get(key)
            if old is None or (
                record["item"] is not old["item"]
                or record["result"] is not old["result"]
                or record["parents"] != old["parents"]
                or record.get("saved_checkpoint") != old.get("saved_checkpoint")
            ):
                dirty.add(shard)
                record_digests[key] = _digest(_encode(record, sort_keys=True))
            else:
                record_digests[key] = previous_digests[key]
            summaries[key] = record["summary"]
            item = record["item"]
            for parent in item.get("depends_on", ()):
                children[parent].append(key)
            for path in _recorded_md_paths(record):
                md_sources[path].append(key)
        dirty.update(self._shard_id(key) for key in previous.keys() - self.records.keys())
        shards = {}
        for shard, records in sorted(groups.items()):
            if shard not in dirty:
                shards[shard] = self.manifest["shards"][shard]
                continue
            raw = _encode(
                dict(
                    scope=self.scope_digest,
                    id=shard,
                    records={
                        key: {field: value for field, value in record.items() if field != "summary"}
                        for key, record in records.items()
                    },
                )
            )
            digest = _digest(raw)
            if digest not in self._verified_shards:
                self._write(self.shards, digest, raw)
            shards[shard] = digest
        raw = _encode(
            dict(
                scope=self.scope,
                rows=summaries,
                shards=shards,
                record_digests=record_digests,
                requires_replay=requires_replay,
                children=children,
                md_sources=md_sources,
            )
        )
        token = _digest(raw)
        if token != since or self.manifest is None:
            self._write(self.path, token, raw)
        removed = []
        if self.previous is not None:
            removed = sorted(self.manifest["rows"].keys() - self.records.keys())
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
            **({"unavailable_ids": sorted(self.unavailable_ids)} if self.unavailable_ids else {}),
            baseline="restored"
            if self.unavailable_ids
            else "matched"
            if self.previous is not None
            else "unavailable"
            if since
            else "initial",
        )

    def _write(self, directory, digest, raw):
        if self._read(digest, directory=directory) == raw:
            return
        with tempfile.NamedTemporaryFile(dir=directory, delete=False) as stream:
            temp = Path(stream.name)
            try:
                stream.write(raw)
                stream.flush()
                os.fsync(stream.fileno())
                stream.close()
                os.replace(temp, directory / (digest + ".json"))
                self.bytes_written += len(raw)
            finally:
                temp.unlink(missing_ok=True)
