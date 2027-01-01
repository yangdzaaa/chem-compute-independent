"""Immutable local replay snapshots. No shared mutable 'latest' pointer."""

import hashlib
import json
import os
import re
import stat
import tempfile
import zlib
from collections import defaultdict
from collections.abc import Iterable
from errno import ELOOP, ENOENT, ENOTDIR
from pathlib import Path
from typing import Any


def _encode(value: object, *, sort_keys: bool = False) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, allow_nan=False, separators=(",", ":"), sort_keys=sort_keys
    ).encode()


def same_input(left: object, right: object) -> bool:
    """Compare persisted JSON values without Python's True == 1 coercion."""
    return left is right or _encode(left, sort_keys=True) == _encode(right, sort_keys=True)


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _missing_kinetic_evidence(result: dict[str, Any]) -> bool:
    """Check old open predictions only. Parent digests cover dependent simulations."""
    for output in result["required_followups"]:
        if not isinstance(output, dict):
            continue
        if output.get("type") == "open_mass_action":
            predictions = [output]
        elif output.get("type") == "open_condition_sweep":
            if not output.get("condition_context"):
                return True
            predictions = [row["prediction"] for row in output["conditions"] if "prediction" in row]
        else:
            continue
        for prediction in predictions:
            if (
                "reservoir_formation_per_site_s" not in prediction
                or "flux_resolution_per_site_s" not in prediction
                or any(
                    key in prediction and "unshifted" not in prediction[key]
                    for key in ("che", "potential_response")
                )
            ):
                return True
            review = prediction.get("steady_review", {})
            if "selectivity_sigma" in review and "selectivity_gradient_per_ev" not in review:
                return True
    return False


def _legacy_neb_conflict(item: dict[str, Any], previous: dict[str, Any]) -> bool:
    """On upgrade, only revisit old NEB calculations carrying contradictory labels."""
    data = item.get("handoff")
    if not isinstance(data, dict):
        return False
    reports = [data.get("neb_qualification")]
    steps = data.get("steps")
    for step in steps if isinstance(steps, list) else []:
        if isinstance(step, dict) and isinstance(step.get("neb"), dict):
            reports.append(step["neb"].get("report"))
    links = item.get("neb_from_task_ids")
    if isinstance(links, dict):
        for parent in links.values():
            reports.append(previous[parent]["item"]["handoff"].get("neb_qualification"))
    for report in reports:
        if not isinstance(report, dict) or not isinstance(report.get("harmonic_barriers"), dict):
            continue
        from .periodic_handoff import _neb_primary_context, _temperature_issue

        harmonic = report["harmonic_barriers"]
        try:
            _neb_primary_context(report, harmonic)
            if item.get("task_family") == "periodic_review":
                continue  # This receipt contains no rates. The linked consumer checks its own grid.
            for i, row in enumerate(harmonic.get("temperature_rows", [])):
                parts = {k: state["temperature_rows"][i] for k, state in harmonic["states"].items()}
                if _temperature_issue(row, parts, context_only=True):
                    return True
        except (ValueError, KeyError, IndexError, TypeError):
            return True
    return False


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
        self.indices = self.path / "indices"
        self.indices.mkdir(mode=0o700, exist_ok=True)
        self._check_directory(self.indices, uid)
        refs = [task[k] for k in ("project_id", "source_ref", "batch_ref")]
        if not all(isinstance(v, str) and v.strip() for v in refs):
            raise ValueError("project_source_and_batch_required")
        project = Path(os.environ.get("CHEM_COMPUTE_PROJECT_ROOT") or Path.cwd()).resolve()
        self.scope = ["bridge.v24", uid, str(project), *refs, task.get("system_ref")]
        self.scope_digest = _digest(_encode(self.scope))
        self.previous = None
        self.unavailable_ids = set()
        self._verified_shards = set()
        self._index_cache = {}
        self._record_cache = None
        self.untouched = set()
        self.bytes_read = self.bytes_written = 0
        self.token = task.get("since_token")
        self.manifest = self._read_manifest(self.token, with_index=not index_only)
        self.records = {}
        if self.manifest is not None and not index_only:
            self.load_previous()

    def load_previous(self):
        if self.manifest is not None:
            if self._with_index(self.manifest) is None:
                self.manifest = None
                return
            self.previous = self._load_records(self.manifest["rows"], recover=True)
            assert self.previous is not None  # Recovery with a manifest returns even a partial record map.
            self.unavailable_ids = self.manifest["rows"].keys() - self.previous.keys()

    @property
    def gates_checked(self):
        # Older batches can retain their solver results after rechecking the
        # source receipts. A fast path may not skip that one-time review.
        return self.manifest is not None and self.manifest.get("source_gate_policy") == "v1"

    @property
    def kinetic_evidence_checked(self) -> bool:
        # Keep the bridge scope stable. Older tokens need one record pass, not a
        # blanket solver refresh or a write to the original immutable manifest.
        return bool(self.manifest and self.manifest.get("kinetic_evidence_policy") == "v2")

    def try_scoped_delta(self, task):
        manifest = self.manifest
        if (
            not self.gates_checked
            or not self.kinetic_evidence_checked
            or task.keys() & {"items", "timeout_s"}
            or task.get("refresh", False) is not False
        ):
            return False
        changed, removed, details = (
            task.get(key, []) for key in ("changes", "removed_ids", "detail_ids")
        )
        resumed, retried = (task.get(key, []) for key in ("resume_ids", "retry_ids"))
        if (
            "changes" not in task
            or not all(
                isinstance(value, list) for value in (changed, removed, details, resumed, retried)
            )
            or not all(isinstance(key, str) for key in [*removed, *details, *resumed, *retried])
        ):
            return False
        updates = {}
        for item in changed:
            if not isinstance(item, dict) or not isinstance(item.get("task_id"), str):
                return False
            deps = item.get("depends_on", [])
            if not isinstance(deps, list) or not all(isinstance(key, str) for key in deps):
                return False
            updates[item["task_id"]] = deps
        if len(updates) != len(changed):
            return False
        known = set(manifest["task_ids"])
        stack = [*updates, *removed, *resumed, *retried, *manifest["replay_ids"]]
        selected = set(stack)
        children = manifest["children"]
        for key in stack:
            fresh = set(children.get(key, ())) - selected
            stack.extend(fresh)
            selected.update(fresh)
        selected.update(details)
        parent_map = defaultdict(list)
        for parent, kids in children.items():
            for child in kids:
                parent_map[child].append(parent)
        stack = list(selected)
        for key in stack:
            fresh = set(updates.get(key, parent_map[key])) - selected
            stack.extend(fresh)
            selected.update(fresh)
        selected &= known
        untouched = known - selected
        if not untouched or len(selected) > len(untouched):
            return False
        self._record_cache = {}
        index = self._read_indices(manifest, sorted({self._shard_id(key) for key in selected}))
        records = self._load_records(selected, recover=True)
        assert records is not None  # gates_checked requires a manifest.
        missing_shards = self._missing_shards(self.shards, manifest["shards"])
        missing_index = self._read_indices(manifest, sorted(missing_shards))
        unavailable = missing_index.keys() if missing_index is not None else set()
        if (
            index is None
            or not selected <= index.keys()
            or missing_index is None
            or not unavailable <= (set(updates) | set(removed))
            or selected - records.keys() != unavailable
            or self._missing_shards(self.indices, manifest["indices"])
        ):
            self._record_cache = None
            return False
        for key, record in records.items():
            record["summary"] = index[key][0]
        self.previous = records
        self.unavailable_ids = set(unavailable)
        self.untouched = untouched
        return True

    def validate_unchanged(self):
        if (
            not self.gates_checked
            or not self.kinetic_evidence_checked
            or self.manifest.get("requires_replay") is not False
        ):
            return None
        if self._missing_shards(self.shards, self.manifest["shards"]) or self._missing_shards(
            self.indices, self.manifest["indices"]
        ):
            return None
        count = self.manifest["total"]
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

    def _read_manifest(self, token, *, with_index=True):
        raw = self._read(token)
        if raw is not None and _digest(raw) == token:
            manifest = json.loads(raw)
            if manifest.get("scope") == self.scope:
                return self._with_index(manifest) if with_index else manifest
        return None

    def _with_index(self, manifest):
        if "rows" in manifest:
            return manifest
        indexed = self._read_indices(manifest, manifest["indices"])
        if indexed is None or len(indexed) != manifest["total"]:
            return None
        manifest.update(
            rows={key: pair[0] for key, pair in indexed.items()},
            record_digests={key: pair[1] for key, pair in indexed.items()},
        )
        return manifest

    def _read_indices(self, manifest, shards):
        rows = {}
        for shard in shards:
            digest = manifest["indices"].get(shard)
            if digest is None:
                continue
            chunk = self._index_cache.get(digest)
            if chunk is None:
                raw = self._read(digest, directory=self.indices)
                if raw is None or _digest(raw) != digest:
                    return None
                chunk = json.loads(zlib.decompress(raw))
                if chunk["scope"] != self.scope_digest or chunk["id"] != shard:
                    return None
                self._index_cache[digest] = chunk
            rows.update(chunk["rows"])
            self._verified_shards.add(digest)
        return rows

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
        try:
            fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        except OSError as exc:
            if exc.errno in (ENOENT, ENOTDIR, ELOOP):
                return None
            raise
        try:
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode):
                return None
            if info.st_uid != self.scope[1] or info.st_mode & 0o077:
                raise ValueError("private_snapshot_file_required")
            with os.fdopen(fd, "rb", closefd=False) as stream:
                raw = stream.read()
        finally:
            os.close(fd)
        self.bytes_read += len(raw)
        return raw

    def _load_records(
        self, keys: Iterable[str], manifest: dict[str, Any] | None = None, *, recover: bool = False,
    ) -> dict[str, dict[str, Any]] | None:
        manifest = self.manifest if manifest is None else manifest
        if manifest is None:
            return None
        keys = set(keys)
        records: dict[str, dict[str, Any]] = {}
        for shard in sorted({self._shard_id(key) for key in keys}):
            digest = manifest["shards"].get(shard)
            chunk = self._record_cache.get(digest) if self._record_cache is not None else None
            if chunk is None:
                raw = self._read(digest, directory=self.shards)
                if raw is None or _digest(raw) != digest:
                    if recover:
                        continue
                    return None
                chunk = json.loads(zlib.decompress(raw))
                if chunk["scope"] != self.scope_digest or chunk["id"] != shard:
                    if recover:
                        continue
                    return None
                if self._record_cache is not None:
                    self._record_cache[digest] = chunk
            self._verified_shards.add(digest)
            records.update((key, record) for key, record in chunk["records"].items() if key in keys)
        if not recover and not keys <= records.keys():
            return None
        if "rows" in manifest:
            for key, record in records.items():
                record["summary"] = manifest["rows"][key]
        return records

    def _missing_shards(self, directory, shards):
        missing = set()
        for shard, digest in shards.items():
            if digest in self._verified_shards:
                continue
            raw = self._read(digest, directory=directory)
            if raw is None or _digest(raw) != digest:
                missing.add(shard)
            else:
                self._verified_shards.add(digest)
        return missing

    def page(self, token, page, detail_ids):
        from bisect import bisect_left

        if isinstance(page, dict) and "trajectory_block" in page:
            from .bridge_trajectory import project_trajectory_block

            if set(page) != {"trajectory_block"} or detail_ids or token is not None:
                raise ValueError("trajectory_block_requires_standalone_projection")
            return project_trajectory_block(page["trajectory_block"])
        if isinstance(page, dict) and "inventory_audit" in page:
            from .bridge_inventory import audit_inventory_trace

            if set(page) != {"inventory_audit"} or detail_ids or token is not None:
                raise ValueError("inventory_audit_requires_standalone_projection")
            return audit_inventory_trace(page["inventory_audit"])
        if page == {"finite_film_schema": True} and page["finite_film_schema"] is True:
            from .bridge_finite_film import FiniteFilm

            if detail_ids or token is not None:
                raise ValueError("finite_film_schema_requires_standalone_projection")
            return dict(
                status="ok", schema=FiniteFilm.model_json_schema(), can_promote_to_success=False
            )
        if self.manifest is None:
            raise ValueError("snapshot_page_requires_available_baseline")
        if not self.gates_checked:
            raise ValueError("source_recheck_required_resend_empty_changes")
        if isinstance(page, dict) and "inspect" in page:
            if set(page) != {"inspect"} or detail_ids:
                raise ValueError("snapshot_inspection_requires_one_projection")
            inspected = self._inspect(token, page["inspect"])
            if not self.kinetic_evidence_checked:
                inspected["kinetic_evidence"] = "legacy_recording_resend_empty_changes"
            return inspected
        keys_order = self.manifest["task_ids"]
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
            or any(
                (position := bisect_left(keys_order, key)) == len(keys_order)
                or keys_order[position] != key
                for key in detail_ids
            )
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
            missing_shards = self._missing_shards(self.shards, self.manifest["shards"])
            unavailable = self._read_indices(self.manifest, sorted(missing_shards))
            if unavailable is None:
                raise ValueError("snapshot_index_shard_unavailable_resend_full_items")
            keys = sorted(unavailable)
            view["unavailable_shards"] = sorted(missing_shards)
            delta = dict(unavailable_only=True, matching_row_count=len(keys))
        elif "compare_to_token" in page:
            comparison_token = page["compare_to_token"]
            comparison = (
                self.manifest
                if comparison_token == token
                else self._read_manifest(comparison_token, with_index=False)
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
            keys = keys_order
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
        start = 0
        if after is not None:
            if not isinstance(after, str):
                raise ValueError("snapshot_page_cursor_must_match_snapshot")
            start = bisect_left(keys, after)
            if start == len(keys) or keys[start] != after:
                position = bisect_left(keys_order, after)
                if position == len(keys_order) or keys_order[position] != after:
                    raise ValueError("snapshot_page_cursor_must_match_snapshot")
                raise ValueError("snapshot_page_cursor_must_match_change_set")
            start += 1
        selected = keys[start : start + limit]
        next_after = selected[-1] if start + limit < len(keys) else None
        summary = (
            unavailable
            if unavailable_only
            else self._read_indices(
                self.manifest, sorted({self._shard_id(key) for key in selected})
            )
        )
        if summary is None or not set(selected) <= summary.keys():
            raise ValueError("snapshot_index_shard_unavailable_resend_full_items")
        records = self._load_records(detail_ids)
        if records is None:
            raise ValueError("snapshot_page_detail_records_unavailable")
        return dict(
            status="ok",
            view="recorded_snapshot",
            **({} if self.kinetic_evidence_checked else {
                "kinetic_evidence": "legacy_recording_resend_empty_changes",
            }),
            snapshot_token=token,
            total=self.manifest["total"],
            **delta,
            rows=[summary[key][0] for key in selected],
            next_after=next_after,
            **({"next_cursor": dict(view, after=next_after)} if next_after else {}),
            details={key: records[key]["result"] for key in detail_ids},
            snapshot_io=dict(read_bytes=self.bytes_read, written_bytes=0),
            solver_invocations=0,
            can_promote_to_success=False,
        )

    def _inspect(self, token, request):
        projections = {
            "md_elapsed", "local_exposure", "finite_film", "kinetic_sweep", "kinetic_channel",
            "kinetic_fit", "kinetic_protocol",
        }
        if (
            not isinstance(request, dict)
            or request.keys() - ({"task_id", "input"} | projections)
            or len(request.keys() & projections) > 1
            or not isinstance(request.get("task_id"), str)
            or request["task_id"] not in self.manifest["task_ids"]
            or type(request.get("input", False)) is not bool
        ):
            raise ValueError("snapshot_inspection_requires_known_task")
        key = request["task_id"]
        summary = self._read_indices(self.manifest, [self._shard_id(key)])
        if summary is None or key not in summary:
            raise ValueError("snapshot_index_shard_unavailable_resend_full_items")
        records = self._load_records([key])
        reply = dict(
            status="ok",
            view="recorded_inspection",
            snapshot_token=token,
            row=summary[key][0],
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
        followups = response["required_followups"]
        result = followups[0] if followups else {}
        if (not request.keys() & projections and isinstance(result, dict)
                and result.get("type") == "open_condition_sweep"):
            from .kinetic_sweep_report import recorded_options

            reply["kinetic_sweep_options"] = recorded_options(result, record)
        if (not request.keys() & projections and response.get("status") == "ok" and isinstance(result, dict)
                and result.get("type") == "open_potential_protocol" and result.get("segments")):
            from .kinetic_protocol_review import step_exchange_available

            first = result["segments"][0]["prediction"]
            reply["kinetic_protocol_options"] = dict(
                step_exchange_available=step_exchange_available(result),
                stage_count=len(result["segments"]), time_s=result["time_s"], indexing="one_based_inclusive",
                species=sorted(result["yield_per_site"])[:12], surface_species=sorted(first["coverage"])[:12],
                species_count=len(result["yield_per_site"]), surface_species_count=len(first["coverage"]),
            )
        if "kinetic_protocol" in request:
            from .kinetic_protocol_review import ProtocolReview, recorded_protocol

            selection_protocol = ProtocolReview.model_validate(request["kinetic_protocol"])
            reply["kinetic_protocol"] = recorded_protocol(record, selection_protocol, token)
        if "kinetic_fit" in request or (
            not request.keys() & projections and isinstance(result, dict) and result.get("mode") == "fit"
            and record["item"].get("handoff", {}).get("model") == "fit_kinetics"
        ):
            from .kinetic_fit_review import FitReview, fit_review

            key_name = "kinetic_fit" if "kinetic_fit" in request else "kinetic_fit_options"
            reply[key_name] = fit_review(result, FitReview.model_validate(request.get("kinetic_fit", {})))
        if "kinetic_channel" in request:
            from .kinetic_channel import ChannelSelection, recorded_channel

            selection = ChannelSelection.model_validate(request["kinetic_channel"])
            sources = {hop.task_id for hop in selection.additional_channels}
            if selection.prediction is not None:
                sources.add(selection.prediction.compare_task_id)
            if selection.reference_from_task_id is not None:
                sources.add(selection.reference_from_task_id)
            if not sources <= set(self.manifest["task_ids"]):
                raise ValueError("snapshot_inspection_requires_known_task")
            others = self._load_records(sources - {key})
            if others is None:
                return dict(reply, detail_status="shard_unavailable")
            reply["kinetic_channel"] = recorded_channel(key, {**others, key: record}, selection)
            reply["snapshot_io"]["read_bytes"] = self.bytes_read
        if "kinetic_sweep" in request:
            from .kinetic_sweep_report import RecordedSweep, recorded_sweep

            options = RecordedSweep.model_validate(request["kinetic_sweep"])
            keys = options.select(key, self.manifest["task_ids"])
            pages = self._load_records(keys - {key}, recover=True) or {}
            selected = {**pages, key: record}
            trace = None
            if (isinstance(result, dict) and not (options.candidate_pages or options.barrier_variant)
                    and (result.get("neb_reference") or (options.local_activation_indices and options.transition_state))):
                from .kinetic_sweep_report import neb_trace

                # A local review stores its own request, not a copy of the bound network.
                baseline = record["item"].get("barrier_from_task", {}).get("task_id", key)
                owner = selected.get(baseline)
                if owner is None and baseline in record["parents"]:
                    owner = (self._load_records([baseline], recover=True) or {}).get(baseline)
                if owner is not None and options.local_activation_indices and options.transition_state:
                    selected[baseline] = owner
                if result.get("neb_reference"):
                    trace = neb_trace(token, result, baseline, owner)
            reply["kinetic_sweep"] = recorded_sweep(options, key, keys, selected, neb_trace=trace)
            reply["snapshot_io"]["read_bytes"] = self.bytes_read
        if "md_elapsed" in request:
            from .bridge_md_elapsed import inspect_md_layer

            reply["md_elapsed"] = (
                inspect_md_layer(result, request["md_elapsed"])
                if result.get("md_source")
                else {"status": "missing_md_evidence"}
            )
        if "local_exposure" in request:
            from .joint_exposure import inspect_exposure

            reply["local_exposure"] = inspect_exposure(result, request["local_exposure"])
        if "finite_film" in request:
            from .bridge_finite_film import solve_finite_film

            if response["status"] != "ok":
                raise ValueError("finite_film_requires_completed_MKM_prediction")
            is_sweep = result.get("type") == "open_condition_sweep"
            receipt = (
                _digest(_encode(record["parents"], sort_keys=True)) if is_sweep else summary[key][1]
            )
            reply["finite_film"] = solve_finite_film(
                result,
                request["finite_film"],
                f"snapshot:{token}:{key}",
                model_scope=f"{self.scope_digest}:{key}:{receipt}",
            )
            reply["solver_invocations"] = 1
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
        shards = sorted(
            shard
            for shard, digest in current["indices"].items()
            if digest != baseline["indices"].get(shard)
        )
        before, after = self._read_indices(baseline, shards), self._read_indices(current, shards)
        if before is None or after is None:
            raise ValueError("snapshot_index_shard_unavailable_resend_full_items")
        changes = sorted(key for key, pair in after.items() if before.get(key) != pair)
        old_ids, new_ids = baseline["task_ids"], current["task_ids"]
        removed = sorted(set(old_ids).difference(new_ids)) if old_ids != new_ids else []
        return changes, removed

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
            or not set(removed) <= set(self.manifest["task_ids"])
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
            and same_input(item, old["item"])
            and (self.kinetic_evidence_checked or (
                not _legacy_neb_conflict(item, self.previous or {})
                and (self.manifest.get("kinetic_evidence_policy") == "v1"
                     or not _missing_kinetic_evidence(old["result"]))
            ))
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
            or any(not same_input(old["item"][k], item[k]) for k in item if k != "handoff")
            or model not in {"fit_kinetics", "lattice_kmc"}
        ):
            raise ValueError("resume_item_identity_changed")
        ignored = (
            {"checkpoint", "max_forward_solves"}
            if model == "fit_kinetics"
            else {"checkpoint", "options"}
        )
        if "checkpoint" in handoff or not same_input(
            {k: v for k, v in original.items() if k not in ignored},
            {k: v for k, v in handoff.items() if k not in ignored},
        ):
            raise ValueError("resume_checkpoint_document_changed")
        if model == "lattice_kmc" and not same_input(
            {k: v for k, v in original["options"].items() if k != "event_budget"},
            {k: v for k, v in handoff["options"].items() if k != "event_budget"},
        ):
            raise ValueError("resume_checkpoint_options_changed")
        return dict(handoff, checkpoint=old["checkpoint"])

    def finish(self, rows, since, *, replay_ids):
        if (
            self.gates_checked
            and self.kinetic_evidence_checked
            and self.previous is not None
            and not self.unavailable_ids
            and self.records.keys() == self.previous.keys()
            and all(
                row["item"] is self.previous[k]["item"]
                and row["result"] is self.previous[k]["result"]
                and row["parents"] == self.previous[k]["parents"]
                and same_input(row.get("saved_checkpoint"), self.previous[k].get("saved_checkpoint"))
                for k, row in self.records.items()
            )
        ):
            return dict(
                rows=[],
                total=len(rows) + len(self.untouched),
                removed_ids=[],
                snapshot_token=since,
                baseline="matched",
            )
        groups = {}
        summaries = {}
        dirty = set()
        record_digests = {}
        children = defaultdict(list)
        md_sources = defaultdict(list)
        previous = self.previous or {}
        previous_digests = self.manifest.get("record_digests", {}) if self.manifest else {}
        if self.untouched:
            index = self._read_indices(
                self.manifest, sorted({self._shard_id(key) for key in previous})
            )
            previous_digests = {key: pair[1] for key, pair in index.items()}
            for parent, keys in self.manifest["children"].items():
                children[parent].extend(key for key in keys if key in self.untouched)
            for path, keys in self.manifest["md_sources"].items():
                md_sources[path].extend(key for key in keys if key in self.untouched)
        for key in sorted(self.records):
            record = self.records[key]
            shard = self._shard_id(key)
            groups.setdefault(shard, {})[key] = record
            old = previous.get(key)
            if old is None or (
                record["item"] is not old["item"]
                or record["result"] is not old["result"]
                or record["parents"] != old["parents"]
                or not same_input(record.get("saved_checkpoint"), old.get("saved_checkpoint"))
            ):
                dirty.add(shard)
                record_digests[key] = _digest(_encode(record, sort_keys=True))
            else:
                record_digests[key] = previous_digests[key]
            summaries[key] = record["summary"]
            # Keep malformed declarations in the original evidence, never in the index.
            for parent in record["parents"]:
                children[parent].append(key)
            for path in _recorded_md_paths(record):
                md_sources[path].append(key)
        dirty.update(
            self._shard_id(key)
            for key in (previous.keys() | self.unavailable_ids) - self.records.keys()
        )
        shards, indices = {}, {}
        if self.untouched:
            inherited = self._read_indices(self.manifest, sorted(dirty))
            if inherited is None:
                raise ValueError("snapshot_changed_during_scoped_delta")
            remainder = self._load_records(inherited.keys() & self.untouched)
            if remainder is None:
                raise ValueError("snapshot_changed_during_scoped_delta")
            for key, record in remainder.items():
                groups.setdefault(self._shard_id(key), {})[key] = record
                summaries[key], record_digests[key] = inherited[key]
            shards = {
                key: digest for key, digest in self.manifest["shards"].items() if key not in dirty
            }
            indices = {
                key: digest for key, digest in self.manifest["indices"].items() if key not in dirty
            }
        for shard, records in sorted(groups.items()):
            if shard not in dirty:
                shards[shard] = self.manifest["shards"][shard]
                indices[shard] = self.manifest["indices"][shard]
                continue
            raw = _encode(
                dict(
                    scope=self.scope_digest,
                    id=shard,
                    records={
                        key: {field: value for field, value in record.items() if field != "summary"}
                        for key, record in sorted(records.items())
                    },
                )
            )
            raw = zlib.compress(raw, 1)
            digest = _digest(raw)
            if digest not in self._verified_shards:
                self._write(self.shards, digest, raw)
            shards[shard] = digest
            index = zlib.compress(
                _encode(
                    dict(
                        scope=self.scope_digest,
                        id=shard,
                        rows={
                            key: [summaries[key], record_digests[key]] for key in sorted(records)
                        },
                    )
                ),
                1,
            )
            fingerprint = _digest(index)
            if fingerprint not in self._verified_shards:
                self._write(self.indices, fingerprint, index)
            indices[shard] = fingerprint
        raw = _encode(
            dict(
                scope=self.scope,
                source_gate_policy="v1",
                kinetic_evidence_policy="v2",
                shards=dict(sorted(shards.items())),
                indices=dict(sorted(indices.items())),
                total=len(self.records) + len(self.untouched),
                task_ids=sorted(self.records.keys() | self.untouched),
                requires_replay=bool(replay_ids),
                replay_ids=sorted(replay_ids),
                children={
                    key: sorted(values) for key, values in sorted(children.items()) if values
                },
                md_sources={
                    key: sorted(values) for key, values in sorted(md_sources.items()) if values
                },
            )
        )
        token = _digest(raw)
        if token != since or self.manifest is None:
            self._write(self.path, token, raw)
        removed = []
        if self.previous is not None:
            removed = sorted(set(self.manifest["task_ids"]) - self.records.keys() - self.untouched)
            rows = [
                row
                for row in rows
                if self.records[row["task_id"]] != self.previous.get(row["task_id"])
            ]
        return dict(
            rows=rows,
            removed_ids=removed,
            total=len(self.records) + len(self.untouched),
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
