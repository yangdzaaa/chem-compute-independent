"""Join historical manifests and allocation receipts without live scheduler claims."""

import hashlib
import json
import re
import zlib
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from itertools import batched
from pathlib import PurePosixPath
from typing import Protocol

from chem_compute_core.energy_evidence import same_evidence_value

from .bridge_snapshot import Snapshot, _digest, _encode
from .result_cost import (
    ACTIVE_STATES,
    DIMENSIONS,
    FAILED_STATES,
    _accounting_epoch,
    _accounting_finished,
    _accounting_state,
    _cost_bounds,
    _cost_lower_bound,
    _identity_mismatch,
    _number,
    _outcomes,
    _scheduler_observation,
    _stats,
    check_distinct_allocations,
    observed_attempt,
)

_PATH = re.compile(r"([A-Z][a-z]?)_([a-zA-Z0-9]+)/[0-9]+_([^/]+)")
_SHA256 = re.compile(r"[0-9a-f]{64}")
_GROUP_BY = ("metal", "facet", "adsorbate")
_TERMINAL = FAILED_STATES | {"COMPLETED"}
_CURSOR_VERSION = "historical-group.v1"
_SNAPSHOT_VERSION = "historical-cost.v1"
_RECORD_KEYS = {
    "inputs": "rel",
    "receipts": "job_id",
    "snapshot": "job_id",
    "allocations": "JobId",
    "reviews": "job_id",
}
_METADATA = {"remote_root", "snapshot_observed_s", "snapshot_error"}
_AGE_FIELDS = {"as_of_s", "max_observation_age_s"}
_GROUP_CHUNK = 128


class HistoricalSnapshot:
    """Reuse the bridge's private content-addressed files for archive replay."""

    def __init__(self):
        self.store = Snapshot(
            dict(
                project_id="campaign-evidence",
                source_ref="historical-cost",
                batch_ref=_SNAPSHOT_VERSION,
            ),
            index_only=True,
        )
        self._record_reads = {}

    def _read(self, token, *, directory=None, retain=False):
        if directory == self.store.shards and token in self._record_reads:
            return self._record_reads[token]
        raw = self.store._read(token, directory=directory)
        if raw is None or _digest(raw) != token:
            raise ValueError("historical_snapshot_unavailable_resend_full_history")
        value = json.loads(zlib.decompress(raw)) if directory is not None else json.loads(raw)
        if retain:
            self._record_reads[token] = value
        return value

    def _write(self, value, *, directory=None):
        raw = _encode(value, sort_keys=True)
        if directory is not None:
            raw = zlib.compress(raw, 1)
        token = _digest(raw)
        self.store._write(directory or self.store.path, token, raw)
        return token

    def manifest(self, token):
        if not isinstance(token, str) or not _SHA256.fullmatch(token):
            raise ValueError("invalid_historical_snapshot_ref")
        manifest = self._read(token)
        if (
            not isinstance(manifest, dict)
            or manifest.get("scope") != self.store.scope
            or manifest.get("version") != _SNAPSHOT_VERSION
        ):
            raise ValueError("historical_snapshot_scope_mismatch")
        return manifest

    @staticmethod
    def record_shard(key):
        return _digest(key.encode())[:2]

    def source(self, manifest, changes=()):
        records = {key: {} for key in _RECORD_KEYS}
        revised = {
            self.record_shard(str(change["id"]))
            for change in changes
            if isinstance(change, dict) and "id" in change
        }
        for shard, token in manifest["records"].items():
            for name, rows in self._read(
                token,
                directory=self.store.shards,
                retain=shard in revised,
            ).items():
                records[name].update(rows)
        return records

    def repair_records(self, manifest, repair):
        """Restore the exact original shard, using only its caller-supplied archive rows."""
        if not isinstance(repair, dict):
            raise ValueError("invalid_historical_shard_repair")
        shard = repair.get("shard")
        supplied = repair.get("records")
        if (
            not isinstance(shard, str)
            or shard not in manifest["records"]
            or not isinstance(supplied, dict)
            or supplied.keys() - _RECORD_KEYS.keys()
        ):
            raise ValueError("invalid_historical_shard_repair")
        records = {
            name: _index(rows, _RECORD_KEYS[name]) for name, rows in supplied.items() if rows
        }
        if any(self.record_shard(key) != shard for rows in records.values() for key in rows):
            raise ValueError("historical_shard_repair_identity_mismatch")
        token = manifest["records"][shard]
        raw = zlib.compress(_encode(records, sort_keys=True), 1)
        if _digest(raw) != token:
            raise ValueError("historical_shard_repair_digest_mismatch")
        self.store._write(self.store.shards, token, raw)
        return shard

    def publish(self, spec, report, *, prior=None, retained=None):
        retained = retained or {}
        records = defaultdict(lambda: defaultdict(dict))
        for name, key in _RECORD_KEYS.items():
            for identifier, row in _index(spec.get(name, ()), key).items():
                shard = self.record_shard(identifier)
                if shard not in retained:
                    records[shard][name][identifier] = row
        record_tokens = dict(retained)
        record_tokens.update(
            (key, self._write(shard, directory=self.store.shards)) for key, shard in records.items()
        )
        groups = [
            self._write(list(chunk), directory=self.store.indices)
            for chunk in batched(report["groups"], _GROUP_CHUNK)
        ]
        summary = {
            k: v for k, v in report.items() if k not in {"groups", "details", "next_group_cursor"}
        }
        return self._write(
            dict(
                scope=self.store.scope,
                version=_SNAPSHOT_VERSION,
                records=record_tokens,
                groups=groups,
                group_by=spec.get("group_by", _GROUP_BY),
                summary=summary,
                metadata={k: spec[k] for k in _METADATA if k in spec},
                parent=prior,
            )
        )

    def groups(self, manifest, start, stop):
        for index in range(start // _GROUP_CHUNK, (stop + _GROUP_CHUNK - 1) // _GROUP_CHUNK):
            groups = self._read(manifest["groups"][index], directory=self.store.indices)
            base = index * _GROUP_CHUNK
            yield from groups[max(0, start - base) : stop - base]

    def details(self, manifest, ids):
        loaded = {}

        def shard(key):
            index = self.record_shard(key)
            if index not in loaded:
                token = manifest["records"].get(index)
                loaded[index] = self._read(token, directory=self.store.shards) if token else {}
            return loaded[index]

        details = {}
        for jid in ids:
            records = shard(jid)
            receipt = records.get("receipts", {}).get(jid)
            if receipt is None:
                raise ValueError("unknown_historical_job")
            rel = receipt["workdir"]
            details[jid] = dict(
                receipt=receipt,
                manifest=shard(rel)["inputs"][rel],
                snapshot=records.get("snapshot", {}).get(jid),
                allocation=records.get("allocations", {}).get(jid),
                review=records.get("reviews", {}).get(jid),
                excluded_reference=rel.endswith("/00_clean"),
            )
        return details

    def page(self, token, manifest, spec):
        ids = _detail_ids(spec)
        if len(ids) > 500:
            raise ValueError("historical_snapshot_detail_limit_exceeded")
        limit = spec.get("group_limit", 20)
        cursor = spec.get("group_cursor")
        if type(limit) is not int or not 0 <= limit <= 500 or (not limit and cursor):
            raise ValueError("snapshot_group_limit_must_be_between_0_and_500")
        start = 0
        total = manifest["summary"]["group_count"]
        filter_values = spec.get("group_filter")
        matching = None
        cursor_token = token
        if filter_values is not None:
            if (
                not isinstance(filter_values, dict)
                or not filter_values
                or filter_values.keys() - set(manifest["group_by"])
                or any(not isinstance(value, str) for value in filter_values.values())
            ):
                raise ValueError("invalid_historical_group_filter")
            cursor_token = _digest(_encode([token, filter_values], sort_keys=True))
            matching = [
                row
                for row in self.groups(manifest, 0, total)
                if all(row.get(key) == value for key, value in filter_values.items())
            ]
            total = len(matching)
        if cursor is not None:
            if not isinstance(cursor, str) or not re.fullmatch(
                r"[0-9a-f]{64}:[1-9][0-9]{0,11}", cursor
            ):
                raise ValueError("invalid_historical_group_cursor")
            previous, offset = cursor.split(":")
            if previous != cursor_token:
                raise ValueError("historical_group_cursor_changed")
            start = int(offset)
        if cursor is not None and start >= total:
            raise ValueError("invalid_historical_group_cursor")
        stop = min(start + limit, total)
        if matching is not None:
            groups = matching[start:stop]
        else:
            groups = list(self.groups(manifest, start, stop)) if limit else []
        changes = self.change_page(token, manifest, spec)
        details = self.details(manifest, ids)
        return dict(
            manifest["summary"],
            groups=groups,
            snapshot_ref=token,
            details=details,
            report_boundary=_report_boundary(ids, details),
            **changes,
            **self.handoff_page(token, manifest, spec),
            **_observation_age(manifest["metadata"], spec),
            **(
                {"matching_group_count": total, "matching_totals": _group_totals(matching)}
                if matching is not None
                else {}
            ),
            next_group_cursor=f"{cursor_token}:{stop}" if limit and stop < total else None,
            snapshot_io=dict(
                read_bytes=self.store.bytes_read, written_bytes=self.store.bytes_written
            ),
        )

    def handoff_page(self, token, manifest, spec):
        """Discover exceptions from the saved archive, not from a live scheduler."""
        if "handoff_limit" not in spec and "handoff_cursor" not in spec:
            return {}
        limit = spec.get("handoff_limit", 100)
        if type(limit) is not int or not 1 <= limit <= 500:
            raise ValueError("invalid_historical_handoff_limit")
        filters = spec.get("group_filter") or {}
        scope = _digest(_encode(["handoff.v1", token, filters], sort_keys=True))
        cursor = spec.get("handoff_cursor")
        offset = 0
        if cursor is not None:
            if not isinstance(cursor, str) or not re.fullmatch(r"[0-9a-f]{64}:[1-9][0-9]{0,11}", cursor):
                raise ValueError("invalid_historical_handoff_cursor")
            prefix, start = cursor.split(":")
            if prefix != scope:
                raise ValueError("historical_handoff_cursor_changed")
            offset = int(start)

        # Older snapshots also have the original records. Do not infer IDs
        # from the order of groups, or treat a missing receipt as no execution.
        records = self.source(manifest)
        fields = tuple(manifest["group_by"])
        labels, _, references = _input_manifest(records["inputs"], fields)
        submitted = defaultdict(list)
        for jid, receipt in records["receipts"].items():
            submitted[receipt["workdir"]].append(jid)
        counts = Counter()
        rows = []
        total = 0
        for rel in sorted(labels.keys() - references):
            for jid in sorted(submitted[rel]) or [None]:
                allocation = _scheduler_observation(records["allocations"].get(jid))
                group = dict(zip(fields, labels[rel], strict=True))
                if allocation and allocation.get("hardware") and "hardware" in group:
                    group["hardware"] = str(allocation["hardware"])
                if any(group[key] != value for key, value in filters.items()):
                    continue
                state = _accounting_state(allocation) if allocation else None
                if jid is None:
                    reason = "missing_submission_receipt"
                elif not allocation:
                    reason = "missing_allocation"
                elif state in {"PENDING", "QUEUED", "SUBMITTED", "REQUEUED", "REQUEUE_HOLD", "REQUEUE_FED"}:
                    reason = "waiting"
                elif state in FAILED_STATES:
                    reason = "cancelled" if state in {"CANCELED", "CANCELLED"} else "failed"
                elif state == "UNKNOWN":
                    reason = "unknown"
                else:
                    continue
                if offset <= total < offset + limit:
                    row = dict(workdir=rel, reason=reason)
                    if jid is not None:
                        snapshot = records["snapshot"].get(jid) or {}
                        row.update(job_id=jid, allocation_state=state, historical_state=snapshot.get("state"))
                        # A project may have reused the same ID and relative input
                        # under a different root. Preserve the original binding
                        # even when no scheduler or allocation receipt survived.
                        target, task = _check_job_binding(
                            records["receipts"][jid], snapshot, allocation, records["reviews"].get(jid)
                        )
                        remote = snapshot.get("workdir") or (allocation or {}).get("WorkDir")
                        if not remote and (root := manifest["metadata"].get("remote_root")):
                            remote = f"{_remote_path(root).rstrip('/')}/{rel}"
                        for key, value in (("target", target), ("task_id", task), ("remote_workdir", remote)):
                            if value:
                                row[key] = value
                    rows.append(row)
                counts[reason] += 1
                total += 1
        if offset and offset >= total:
            raise ValueError("invalid_historical_handoff_cursor")
        end = offset + limit
        return dict(handoff=rows, handoff_counts=dict(counts),
                    next_handoff_cursor=f"{scope}:{end}" if end < total else None)

    def change_page(self, token, current, spec):
        comparison = spec.get("compare_to_ref")
        cursor = spec.get("change_cursor")
        if comparison is None:
            if cursor is not None or "change_limit" in spec:
                raise ValueError("historical_change_page_requires_comparison")
            return {}
        previous = current if comparison == token else self.manifest(comparison)
        limit = spec.get("change_limit", 100)
        if type(limit) is not int or not 1 <= limit <= 500:
            raise ValueError("historical_change_limit_must_be_between_1_and_500")
        offset = 0
        if cursor is not None:
            if not isinstance(cursor, str) or not re.fullmatch(
                r"[0-9a-f]{64}:[0-9a-f]{64}:[1-9][0-9]{0,11}", cursor
            ):
                raise ValueError("invalid_historical_change_cursor")
            current_ref, compare_ref, start = cursor.split(":")
            if (current_ref, compare_ref) != (token, comparison):
                raise ValueError("historical_change_cursor_changed")
            offset = int(start)
        before, after = previous["records"], current["records"]
        rows = []
        for shard in sorted(before.keys() | after.keys()):
            if before.get(shard) == after.get(shard):
                continue
            a = self._read(before[shard], directory=self.store.shards) if shard in before else {}
            b = self._read(after[shard], directory=self.store.shards) if shard in after else {}
            for name in a.keys() | b.keys():
                original, revised = a.get(name, {}), b.get(name, {})
                rows.extend(
                    (name, key, "changed") for key in revised if original.get(key) != revised[key]
                )
                rows.extend((name, key, "removed") for key in original.keys() - revised.keys())
        rows.sort()
        if offset and offset >= len(rows):
            raise ValueError("invalid_historical_change_cursor")
        changed = defaultdict(list)
        removed = defaultdict(list)
        end = offset + limit
        for name, key, operation in rows[offset:end]:
            (changed if operation == "changed" else removed)[name].append(key)
        return dict(
            changed_records={k: sorted(v) for k, v in changed.items() if v},
            removed_records={k: sorted(v) for k, v in removed.items() if v},
            changed_record_count=len(rows),
            next_change_cursor=f"{token}:{comparison}:{end}" if end < len(rows) else None,
            metadata_changed=current["metadata"] != previous["metadata"],
        )


def _detail_ids(spec):
    ids = spec.get("detail_ids", [])
    if not isinstance(ids, list) or any(type(jid) not in (str, int) for jid in ids):
        raise ValueError("invalid_historical_detail_ids")
    return list(dict.fromkeys(map(str, ids)))


def _report_boundary(requested, details):
    return dict(
        scope="supplied historical archive",
        summary_includes="cohort totals and selected groups",
        details_requested=sorted(requested),
        details_returned=len(details),
        scientific_claim_release=False,
    )


def _group_totals(groups):
    totals = {"receipts": sum(group["receipts"] for group in groups)}
    for field in ("historical_states", "allocation_states", "scientific_evidence"):
        counter = Counter()
        for group in groups:
            counter.update(group[field])
        totals[field] = dict(counter)
    for metric in ("dft_core_hours", "gpu_hours"):
        counts = sum(group[metric]["n"] for group in groups)
        missing = sum(group[metric]["unknown"] for group in groups)
        observed = sum(group[metric]["sum"] or 0 for group in groups)
        totals[metric] = dict(
            n=counts,
            unknown=missing,
            sum=observed if counts else None,
            mean=observed / counts if counts else None,
        )
        lower = sum(group[metric + "_bounds"][0] for group in groups)
        if not _number(lower):
            raise ValueError(f"cost_sum_overflow: {metric}")
        totals[metric + "_bounds"] = [lower, None if missing or not counts else observed]
    return totals


def _observation_age(metadata, spec):
    if "max_observation_age_s" not in spec and "as_of_s" not in spec:
        return {}
    as_of = spec.get("as_of_s")
    maximum = spec.get("max_observation_age_s")
    if not _number(as_of) or as_of < 0 or not _number(maximum) or maximum < 0:
        raise ValueError("invalid_historical_observation_age_request")
    observed = metadata.get("snapshot_observed_s")
    age = as_of - observed if observed is not None else None
    if age is not None and age < 0:
        raise ValueError("historical_observation_follows_as_of")
    return dict(
        observation_age=dict(
            age_s=age,
            status="unknown" if age is None else "stale" if age > maximum else "within_age_budget",
            max_age_s=maximum,
        )
    )


def _apply_snapshot_changes(records, changes):
    if not isinstance(changes, list):
        raise ValueError("invalid_historical_snapshot_changes")
    seen, touched = set(), set()
    for change in changes:
        if not isinstance(change, dict) or not isinstance(change.get("collection"), str):
            raise ValueError("invalid_historical_snapshot_change")
        name = change["collection"]
        key = _RECORD_KEYS.get(name)
        identity = change.get("id")
        if key is None or type(identity) not in (str, int) or not str(identity).strip():
            raise ValueError("invalid_historical_snapshot_change")
        identity = str(identity)
        if (name, identity) in seen:
            raise ValueError("conflicting_historical_snapshot_change")
        seen.add((name, identity))
        if change.get("action") == "remove" and "row" not in change:
            if identity not in records[name]:
                raise ValueError("unknown_historical_snapshot_removal")
            del records[name][identity]
            touched.add(identity)
        elif (
            change.get("action") == "upsert" and isinstance(change.get("row"), dict)
            and type(change["row"].get(key)) in (str, int) and str(change["row"][key]) == identity
        ):
            row = {**change["row"], key: identity}
            if records[name].get(identity) != row:
                records[name][identity] = row
                touched.add(identity)
        else:
            raise ValueError("invalid_historical_snapshot_change")
    return touched


def history(spec):
    token = spec.get("snapshot_ref")
    comparison_keys = {
        "compare_to_ref",
        "change_cursor",
        "change_limit",
        "repair_records",
        "group_filter",
        "handoff_cursor",
    }
    if token is None and spec.get("save_snapshot") is not True:
        if spec.keys() & ({"snapshot_ref", "changes", "snapshot_metadata", "handoff_limit"} | comparison_keys):
            raise ValueError("historical_snapshot_ref_required")
        return _historical_report(spec)
    saved = HistoricalSnapshot()
    if token is None:
        if (
            spec.keys() & ({"changes", "snapshot_metadata"} | comparison_keys)
            or spec.get("group_cursor") is not None
        ):
            raise ValueError("snapshot_publication_requires_new_census")
        source = {k: v for k, v in spec.items() if k not in _AGE_FIELDS}
        report = _historical_report({**source, "group_limit": None, "detail_ids": []})
        _observation_age(source, spec)
        token = saved.publish(spec, report)
        manifest = saved.manifest(token)
    else:
        if spec.keys() & (_RECORD_KEYS.keys() | _METADATA | {"group_by", "save_snapshot"}):
            raise ValueError("historical_snapshot_requires_reference_or_inline_records")
        manifest = saved.manifest(token)
        if "repair_records" in spec:
            if spec.keys() & {"changes", "snapshot_metadata"}:
                raise ValueError("historical_shard_repair_requires_unmodified_reference")
            shard = saved.repair_records(manifest, spec["repair_records"])
            return dict(saved.page(token, manifest, spec), repaired_shard=shard)
        if "changes" in spec or "snapshot_metadata" in spec:
            if any(spec.get(key) is not None for key in ("group_cursor", "change_cursor", "handoff_cursor")):
                raise ValueError("historical_snapshot_revision_cannot_page")
            changes = spec.get("changes", [])
            metadata = spec.get("snapshot_metadata", {})
            if not isinstance(metadata, dict) or metadata.keys() - {
                "snapshot_observed_s",
                "snapshot_error",
            }:
                raise ValueError("invalid_historical_snapshot_metadata")
            at = metadata.get("snapshot_observed_s")
            old = manifest["metadata"].get("snapshot_observed_s")
            if (
                old is not None
                and "snapshot_observed_s" in metadata
                and (not _number(at) or at < old)
            ):
                raise ValueError("historical_snapshot_observation_reversed")
            if changes == [] and all(manifest["metadata"].get(k) == v for k, v in metadata.items()):
                return saved.page(token, manifest, spec)
            if changes == []:
                updated = {**manifest["metadata"], **metadata}
                _validate_observation_metadata(updated)
                _observation_age(updated, spec)
                summary = {
                    **manifest["summary"],
                    "snapshot_observed_s": updated.get("snapshot_observed_s"),
                    "snapshot_error": updated.get("snapshot_error"),
                }
                manifest = dict(manifest, parent=token, metadata=updated, summary=summary)
                token = saved._write(manifest)
                return saved.page(token, manifest, spec)
            if not isinstance(changes, list):
                raise ValueError("invalid_historical_snapshot_changes")
            records = saved.source(manifest, changes)
            touched = _apply_snapshot_changes(records, changes)
            if not touched and all(manifest["metadata"].get(k) == v for k, v in metadata.items()):
                return saved.page(token, manifest, spec)
            source = {**manifest["metadata"], **metadata, "group_by": manifest["group_by"]}
            source.update((key, list(rows.values())) for key, rows in records.items())
            report = _historical_report(source)
            dirty = {saved.record_shard(key) for key in touched}
            retained = {
                key: value for key, value in manifest["records"].items() if key not in dirty
            }
            token = saved.publish(source, report, prior=token, retained=retained)
            manifest = saved.manifest(token)
    return saved.page(token, manifest, spec)


def _index(rows, key):
    indexed = {}
    for row in rows:
        identity = row.get(key) if isinstance(row, dict) else None
        if type(identity) not in (str, int) or not str(identity).strip():
            raise ValueError("missing_record_identity")
        name = str(identity)
        if type(identity) is int:
            row = {**row, key: name}
        existing = indexed.setdefault(name, row)
        if existing is not row and not same_evidence_value(existing, row):
            raise ValueError(f"conflicting_receipts: {name}")
    return indexed


def _input_manifest(inputs, group_by, *, conflicts=None):
    base_labels = {key: i for i, key in enumerate(_GROUP_BY)}
    strata = {}
    identities = Counter()
    references = set()
    for rel, row in inputs.items():
        match = _PATH.fullmatch(rel)
        if not match:
            raise ValueError("invalid_historical_input_path")
        labels = match.groups()
        if any(row.get(k, v) != v for k, v in zip(_GROUP_BY, labels, strict=True)):
            raise ValueError("historical_input_label_mismatch")
        if rel.endswith("/00_clean"):
            references.add(rel)
        hashes = row.get("hashes", {})
        observed = row.get("observed_hashes", {})
        if (
            not isinstance(hashes, dict)
            or not isinstance(observed, dict)
            or any(
                not isinstance(value, str) or not _SHA256.fullmatch(value)
                for entries in (hashes, observed)
                for value in entries.values()
            )
        ):
            raise ValueError("invalid_historical_input_hash")
        if changed := [k for k, v in observed.items() if hashes.get(k) != v]:
            if conflicts is None:
                raise ValueError("historical_input_hash_mismatch")
            conflicts[rel] = dict(
                reason="historical_input_hash_mismatch", workdir=rel,
                fields=sorted(k for k in changed if isinstance(k, str) and re.fullmatch(r"[A-Za-z0-9_.-]{1,128}", k))[:20],
            )
            continue
        identities[
            "full_hash_match"
            if hashes and hashes == observed
            else "partial_hash_match"
            if observed
            else "no_local_hash_check"
        ] += 1
        strata[rel] = (
            labels
            if group_by == _GROUP_BY
            else tuple(
                labels[base_labels[k]] if k in base_labels else str(row.get(k) or "unknown")
                for k in group_by
            )
        )
    return strata, identities, references


def _remote_path(path):
    if not isinstance(path, str):
        raise ValueError("invalid_historical_remote_path")
    posix = PurePosixPath(path)
    if (
        not posix.is_absolute()
        or ".." in posix.parts
        or path.startswith("//")
        or path != posix.as_posix()
    ):
        raise ValueError("invalid_historical_remote_path")
    return path


def _historical_review(review, workdir, hashes, allocation_state, *, exit_conflict):
    if review is None:
        return "missing_review"
    if (
        workdir is None
        or review.get("workdir") != workdir
        or not hashes.get("POSCAR")
        or hashes["POSCAR"] != review.get("poscar_sha256")
        or not isinstance(review.get("source_ref"), str)
        or not review["source_ref"].strip()
    ):
        raise ValueError("historical_review_identity_mismatch")
    decision = review.get("status")
    if decision not in ("accepted", "rejected", "pending_review"):
        raise ValueError("invalid_historical_review_status")
    if decision != "pending_review" and (
        not isinstance(review.get("artifact_sha256"), str) or not _SHA256.fullmatch(review["artifact_sha256"])
    ):
        raise ValueError("historical_review_needs_artifact_hash")
    if decision == "accepted" and (exit_conflict or allocation_state in (FAILED_STATES | ACTIVE_STATES)):
        raise ValueError("historical_review_allocation_conflict")
    return decision


def _summary(rows):
    decisions = Counter(r["scientific_evidence"] for r in rows)
    terminal = [r for r in rows if r.get("allocation_state") in _TERMINAL]
    dft = _stats(terminal, "dft_core_hours")
    gpu = _stats(terminal, "gpu_hours")
    for stats in (dft, gpu):
        stats["unknown"] += len(rows) - len(terminal)
    return dict(
        matched_arm_pairs=None,
        unassigned_arm_receipts=len(rows),
        receipts=len(rows),
        mapped_inputs=len({r["rel"] for r in rows}),
        historical_states=dict(Counter(r["historical_state"] for r in rows)),
        allocation_states=dict(Counter(r.get("allocation_state") or "missing" for r in rows)),
        scientific_evidence=dict(decisions),
        dft_core_hours=dft,
        gpu_hours=gpu,
        dft_core_hours_bounds=[
            _cost_lower_bound(rows, "dft_core_hours"),
            None if dft["unknown"] else dft["sum"],
        ],
        gpu_hours_bounds=[
            _cost_lower_bound(rows, "gpu_hours"),
            None if gpu["unknown"] else gpu["sum"],
        ],
    )


def _group_page(keys, limit, cursor, selection, indices):
    if limit is None:
        if cursor is not None:
            raise ValueError("historical_cursor_requires_group_limit")
        return keys, None
    if type(limit) is not int or limit < 0 or (not limit and cursor is not None):
        raise ValueError("invalid_historical_group_limit")
    if limit == 0:
        return [], None
    if cursor is None and len(keys) <= limit:
        return keys, None
    revision = hashlib.sha256()
    revision.update(json.dumps((_CURSOR_VERSION, selection), allow_nan=False).encode())
    encoder = json.JSONEncoder(sort_keys=True, allow_nan=False, separators=(",", ":"))
    for records in indices:
        revision.update(b"\n")
        records_in_order = (records[key] for key in sorted(records))
        for batch in batched(records_in_order, 256):
            revision.update(encoder.encode(batch).encode())
    digest = revision.hexdigest()
    start = 0
    if cursor is not None:
        if not isinstance(cursor, str) or not re.fullmatch(r"[a-f0-9]{64}:[0-9]{1,12}", cursor):
            raise ValueError("invalid_historical_group_cursor")
        marker, offset = cursor.split(":")
        if marker != digest:
            raise ValueError("historical_group_cursor_changed")
        start = int(offset)
        if start >= len(keys):
            raise ValueError("invalid_historical_group_cursor")
    stop = start + limit
    return keys[start:stop], f"{digest}:{stop}" if stop < len(keys) else None


def _validate_observation_metadata(spec):
    observed = spec.get("snapshot_observed_s")
    if observed is not None and (not _number(observed) or observed < 0):
        raise ValueError("invalid_historical_snapshot_time")
    error = spec.get("snapshot_error")
    if error is not None and not isinstance(error, str):
        raise ValueError("invalid_historical_snapshot_error")
    return observed, error


class _CheckIdentity(Protocol):
    def __call__(self, row: dict[str, object], /, *receipts: dict[str, object]) -> bool: ...


def _check_job_binding(*records):
    """Older exports omit site and epoch. Never combine contradictory explicit identities."""
    target = epoch = None
    for record in records:
        if record is None:
            continue
        site = record.get("target")
        if site is not None:
            if not isinstance(site, str) or not site.strip():
                raise ValueError("invalid_historical_target")
            if target is not None and site != target:
                raise ValueError("historical_target_mismatch")
            target = site
        allocation = _accounting_epoch(record)
        if record.get("SLUID") is not None and not record["SLUID"]:
            raise ValueError("invalid_scheduler_allocation_epoch")
        if allocation is not None:
            if not isinstance(allocation, str) or not allocation.strip():
                raise ValueError("invalid_scheduler_allocation_epoch")
            if epoch is not None and allocation != epoch:
                raise ValueError("historical_allocation_epoch_mismatch")
            epoch = allocation
    present = [record for record in records if record is not None]
    check_identity: _CheckIdentity = _identity_mismatch
    if check_identity(*present):
        raise ValueError("historical_job_identity_mismatch")
    task_id = next((r["task_id"] for r in present if r.get("task_id") is not None), None)
    return target, task_id


class HistoricalBindingError(ValueError):
    """Keep diagnostics on independent jobs, never publish an incomplete snapshot."""

    def __init__(self, conflicts, jobs):
        super().__init__(conflicts[0]["reason"])
        self.diagnostics = {
            "scope": "unaffected_receipts_only",
            "conflict_count": len(conflicts),
            "conflicts": conflicts[:20],
            "unaffected": _summary(jobs),
        }


def _historical_report(spec):
    inputs = _index(spec["inputs"], "rel")
    receipts = _index(spec["receipts"], "job_id")
    snapshots = _index(spec.get("snapshot", []), "job_id")
    allocations = _index(spec.get("allocations", []), "JobId")
    reviews = _index(spec.get("reviews", []), "job_id")
    if not inputs or (snapshots.keys() | allocations.keys() | reviews.keys()) - receipts.keys():
        raise ValueError("unmatched_history_receipt")
    if any(not isinstance(r.get("workdir"), str) or r["workdir"] not in inputs for r in receipts.values()):
        raise ValueError("unmatched_history_path")
    group_by = spec.get("group_by", _GROUP_BY)
    if (
        not isinstance(group_by, (list, tuple))
        or any(k not in DIMENSIONS for k in group_by)
        or len(set(group_by)) != len(group_by)
    ):
        raise ValueError("invalid_historical_group_by")
    group_by = tuple(group_by)
    input_conflicts = {}
    labels, identities, references = _input_manifest(inputs, group_by, conflicts=input_conflicts)
    hardware_pos = group_by.index("hardware") if "hardware" in group_by else None
    remote_root = spec.get("remote_root")
    if remote_root is not None:
        remote_root = _remote_path(remote_root).rstrip("/")
    for jid, snapshot in snapshots.items():
        rel = receipts[jid]["workdir"]
        path = _remote_path(snapshot.get("workdir"))
        if snapshot.get("state") is not None and not isinstance(snapshot["state"], str):
            raise ValueError("invalid_historical_snapshot_state")
        if not path.endswith("/" + rel):
            raise ValueError("historical_job_directory_mismatch")
        prefix = path[: -(len(rel) + 1)]
        if remote_root is None:
            remote_root = prefix
        elif remote_root != prefix:
            raise ValueError("historical_job_directory_mismatch")
    snapshot_observed, snapshot_error = _validate_observation_metadata(spec)
    jobs = []
    details = {}
    excluded = 0
    chargeable = []
    conflicts = list(input_conflicts.values())
    requested = set(_detail_ids(spec))
    if not requested <= receipts.keys():
        raise ValueError("unknown_historical_job")
    for jid, r in receipts.items():
        rel = r["workdir"]
        if rel in input_conflicts:
            # Never attach a changed input to any existing job or count it
            # as an unsubmitted case. Keep independent receipts inspectable.
            continue
        manifest = inputs[rel]
        allocation = allocations.get(jid)
        review = reviews.get(jid)
        snapshot = snapshots.get(jid)
        try:
            target, task_id = _check_job_binding(r, snapshot, allocation, review)
        except ValueError as exc:
            conflicts.append(dict(job_id=jid, reason=str(exc)))
            continue
        if jid in requested:
            details[jid] = dict(
                receipt=r,
                snapshot=snapshot,
                manifest=manifest,
                allocation=allocation,
                review=review,
                excluded_reference=rel in references,
            )
        if rel in references:
            excluded += 1
            continue
        workdir = f"{remote_root}/{rel}" if remote_root is not None else None
        row = {}
        if allocation is not None:
            if workdir is None:
                raise ValueError("allocation_needs_snapshot_path")
            row = observed_attempt(
                dict(
                    engine="vasp",
                    job_id=jid,
                    task_id=task_id,
                    target=target,
                    remote_workdir=workdir,
                    scheduler_receipt=allocation,
                )
            )
            if row.get("_verified_allocation_epoch") is not None and target:
                chargeable.append(
                    dict(job_id=jid, target=target, _verified_allocation_epoch=row["_verified_allocation_epoch"])
                )
        allocation_state = row.get("scheduler_state")
        key = labels[rel]
        if hardware_pos is not None and row.get("hardware"):
            key = (*key[:hardware_pos], str(row["hardware"]), *key[hardware_pos + 1 :])
        job = dict(
            rel=rel,
            group=key,
            historical_state=(snapshot.get("state") or "unknown") if snapshot else "unknown",
            scientific_evidence=_historical_review(
                review, workdir, manifest.get("hashes", {}), allocation_state,
                exit_conflict=row.get("_exit_conflict", False),
            ),
        )
        if allocation_state is not None:
            job.update(
                allocation_state=allocation_state,
                dft_core_hours=row.get("dft_core_hours"),
                gpu_hours=row.get("gpu_hours"),
                dft_core_hours_lower=row.get("dft_core_hours_lower"),
                gpu_hours_lower=row.get("gpu_hours_lower"),
            )
        jobs.append(job)

    check_distinct_allocations(chargeable)
    if conflicts:
        error = HistoricalBindingError(conflicts, jobs)
        if input_conflicts:
            missing = sorted(labels.keys() - references - {r["workdir"] for r in receipts.values()})
            error.diagnostics.update(
                missing_submission_receipt_count=len(missing),
                missing_submission_receipts=missing[:20],
            )
        raise error
    keys = sorted({row["group"] for row in jobs}) if group_by else []
    selected, next_cursor = _group_page(
        keys,
        spec.get("group_limit"),
        spec.get("group_cursor"),
        (group_by, remote_root, snapshot_observed, snapshot_error),
        (inputs, receipts, snapshots, allocations, reviews),
    )
    groups = {key: [] for key in selected}
    for row in jobs:
        if row["group"] in groups:
            groups[row["group"]].append(row)
    summary = _summary(jobs)
    decisions = summary["scientific_evidence"]
    science = None
    if decisions.get("accepted") or decisions.get("rejected"):
        science = _outcomes(
            ({"accepted": True, "rejected": False}.get(r["scientific_evidence"]) for r in jobs),
            False,
        )
    return dict(
        **summary,
        manifest_inputs=len(inputs),
        unmapped_inputs=len(inputs) - summary["mapped_inputs"],
        reference_inputs=len(references),
        excluded_reference_receipts=excluded,
        adsorption_inputs_without_receipts=len(inputs) - len(references) - summary["mapped_inputs"],
        additional_submission_receipts=len(jobs) - summary["mapped_inputs"],
        input_identity=dict(identities),
        current_status=None,
        snapshot_observed_s=snapshot_observed,
        snapshot_error=snapshot_error,
        **_observation_age(spec, spec),
        scientific_acceptance=science,
        causal_savings=None,
        evidence_coverage=dict(
            submitted_receipts=len(jobs),
            scheduler_snapshots=sum(
                1 for jid in snapshots if receipts[jid]["workdir"] not in references
            ),
            allocation_receipts=sum(
                1 for jid in allocations if receipts[jid]["workdir"] not in references
            ),
            final_core_hour_receipts=summary["dft_core_hours"]["n"],
            final_gpu_hour_receipts=summary["gpu_hours"]["n"],
            resolved_scientific_reviews=decisions.get("accepted", 0) + decisions.get("rejected", 0),
        ),
        report_boundary=_report_boundary(requested, details),
        unit="CPU h",
        comparison_coverage="no_matched_arms_in_submission_receipts",
        details=details,
        group_count=len(keys),
        next_group_cursor=next_cursor,
        groups=[
            dict(zip(group_by, key, strict=True), **_summary(rows)) for key, rows in groups.items()
        ],
    )


def parameter_intervention(row: Mapping[str, object]) -> dict[str, object] | None:
    """Describe reported INCAR changes, never infer the effect of a repair."""
    lineage = row.get("lineage")
    if lineage is None:
        if "incar_changes" not in row and "recovery_report" not in row:
            return None
        lineage = {}
    if not isinstance(lineage, dict):
        raise ValueError("recovery_lineage_mismatch")
    reports: list[Mapping[str, object]] = []
    for item in (row, lineage):
        current = item.get("recovery_report")
        if current is not None:
            if not isinstance(current, dict) or (reports and not same_evidence_value(current, reports[0])):
                raise ValueError("recovery_lineage_mismatch")
            reports.append(current)
    observations = [r["incar_changes"] for r in (row, *reports) if "incar_changes" in r]
    if not observations:
        return {"kind": "unresolved", "incar_changes": None} if reports else None
    changes = observations[0]
    if not isinstance(changes, dict) or any(
        not same_evidence_value(changes, value) for value in observations[1:]
    ):
        raise ValueError("conflicting_incar_changes")
    if any(
        not isinstance(key, str) or not key.strip() or not isinstance(change, dict)
        for key, change in changes.items()
    ):
        raise ValueError("invalid_incar_changes")
    if not changes:
        if not reports:
            return None
        report = reports[0]
        parent, child = report.get("parent_sha256"), report.get("child_sha256")
        before = parent.get("INCAR") if isinstance(parent, dict) else None
        after = child.get("INCAR") if isinstance(child, dict) else None
        if (
            isinstance(before, str) and _SHA256.fullmatch(before) and before == after
            and report.get("readback_verified") is True
            and lineage.get("recovery_mode") == "final_geometry"
        ):
            return {"kind": "unchanged_incar", "incar_changes": {}}
        kind = "unresolved"
    elif len(changes) > 1:
        kind = "multi_parameter_rescue"
    else:
        change = next(iter(changes.values()))
        kind = (
            "single_parameter"
            if {"before", "after"} <= change.keys()
            and not same_evidence_value(change["before"], change["after"])
            else "unresolved"
        )
    return {"kind": kind, "incar_changes": changes}


def recoveries(rows: Sequence[Mapping[str, object]]) -> list[dict[str, object]]:
    """Check parent/child identity before counting continuation costs."""
    index = {(r["system_id"], r["attempt"]): r for r in rows}
    results = []
    for child in rows:
        lin = child.get("lineage")
        if lin is None:
            continue
        if not isinstance(lin, dict):
            raise ValueError("recovery_lineage_mismatch")
        report = lin.get("recovery_report")
        if report is None:
            continue
        attempt = child["attempt"]
        if type(attempt) is not int:
            raise ValueError("invalid_attempt_number")
        parent = index.get((child["system_id"], attempt - 1))
        source = lin.get("source_artifact")
        if (
            not isinstance(report, dict) or not report or not isinstance(source, dict)
            or not parent
            or not parent.get("task_id")
            or not child.get("task_id")
            or child["task_id"] == parent["task_id"]
            or (lin.get("parent_calculation_id") and parent.get("calculation_id")
                and lin["parent_calculation_id"] != parent["calculation_id"])
            or lin.get("parent_task_id") != parent["task_id"]
            or report.get("parent_task_id") != parent["task_id"]
            or lin.get("recovery_mode") != "final_geometry"
            or source.get("name") != "CONTCAR"
            or not isinstance(source.get("sha256"), str) or not _SHA256.fullmatch(source["sha256"])
            or source["sha256"] != report.get("source_contcar_sha256")
            or report.get("geometry_checked") is not True
            or report.get("submission_performed") is not False
            or not isinstance(report.get("incar_changes"), dict)
            or any(not isinstance(change, dict) for change in report["incar_changes"].values())
            or not same_evidence_value(report, child.get("recovery_report", report))
            or type(report.get("readback_verified")) is not bool
        ):
            raise ValueError("recovery_lineage_mismatch")
        for side, task in (("parent", parent), ("child", child)):
            identity = lin.get(side + "_input_identity")
            observed = task.get("input_identity", {})
            if not isinstance(identity, dict) or not isinstance(observed, dict):
                raise ValueError("recovery_input_mismatch")
            hashes = {k: v.get("sha256") for k, v in identity.items() if isinstance(v, dict)}
            if (
                len(hashes) != len(identity) or "POSCAR" not in hashes
                or hashes != report.get(side + "_sha256")
                or any(not isinstance(v, str) or not _SHA256.fullmatch(v) for v in hashes.values())
                or any(
                    not isinstance(observed[k], dict) or observed[k].get("sha256") != v
                    for k, v in hashes.items() if k in observed
                )
            ):
                raise ValueError("recovery_input_mismatch")
        if report["child_sha256"]["POSCAR"] != source["sha256"]:
            raise ValueError("recovery_geometry_mismatch")
        retry_bounds = _cost_bounds([child], "dft_core_hours", _accounting_finished(child))
        results.append(
            dict(
                parent_task_id=parent["task_id"],
                task_id=child["task_id"],
                geometry_readback=report["readback_verified"] is True,
                source_contcar_sha256=source["sha256"],
                incar_changes=report["incar_changes"],
                parameter_intervention=parameter_intervention(child),
                causal_effect=None,
                retry_core_hours=retry_bounds[1],
                retry_core_hours_bounds=retry_bounds,
                checkpoint_reuse=None,
                avoided_core_hours=None,
            )
        )
    return results
