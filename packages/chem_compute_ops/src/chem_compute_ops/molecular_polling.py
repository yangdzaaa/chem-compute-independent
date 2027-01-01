"""Verified append replay with a full prefix hash before reusing mutable input."""

import hashlib
import json
import os
import re
from bisect import bisect_right
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
from typing import Any

from chem_compute_core.molecular_analysis import identity

from .project_field_store import ProjectFieldStore

REVIEW_BUFFER_LIMIT = 24 * 1024 * 1024
PENDING_REVIEW_LIMIT = 16 * 1024
REVISION_BLOCK_BYTES = 1024 * 1024
PROGRESS_BLOCK_BYTES = 256 * 1024


# Only complete lines from one selected job. A module reporting termination
# is not necessarily the cause (e.g. memory allocation during an SCF).
_FAILURE_LINES = re.compile(
    rb"(?im)^[ \t]*+(?![.\d+-])(?:(?P<gaussian>#[pnt]?[ \t]+)|(?P<orca>(?:\|[ \t]*\d+>[ \t]*)?![ \t]*)"
    rb"|(?P<scheduler>slurmstepd:[ \t]*error:[ \t]*)"
    rb"|(?P<normal>Normal termination of Gaussian\b|\*+[ \t]*ORCA TERMINATED NORMALLY\b)"
    rb"|(?P<terminal>(?:ORCA finished by )?error termination\b|ORCA terminated abnormally\b)"
    rb"|(?:\*+[ \t]*)?(?:WARNING[ \t:!]+)?(?:ERROR[ \t]*:[ \t]*)?(?:"
    rb"(?P<basis_error>Basis set data is not found|(?:There are )?No basis functions (?:assigned to|on) atom\b)"
    rb"|(?P<memory_error>galloc:[ \t]*(?:could not|failed to) allocate|malloc failed|out[- ]of[- ]memory\b"
    rb"|(?:not enough|insufficient) memory\b)"
    rb"|(?P<gaussian_scf_criterion>Convergence criterion not met\.)"
    rb"|(?P<scf_convergence>Convergence failure[ \t]*--[ \t]*run terminated|SCF (?:(?:has )?not converged|did not converge|failed to converge)\b)"
    rb"|(?P<optimization_step_limit>Maximum number of optimization cycles reached\b|Number of steps exceeded\b"
    rb"|(?:The )?optimization did not converge but reached the maximum number of optimization cycles\b)"
    rb"|(?P<opt_convergence>Optimization stopped\b|(?:The )?optimization (?:did not converge|has not converged)\b)))"
    rb"|^[ \t]*--[ \t]+(?P<step_limit_gaussian>Number of steps exceeded\b)"
)
_REQUESTED_STEP = re.compile(rb"(?i)(?:^|[ \t])(Opt(?:TS)?|(?:Num|An)?Freq|SP|IRC)(?=[ \t=(]|$)")


_SCHEDULER_LINE = re.compile(
    rb"(?i)(?:\*+[ \t]+(?:JOB|STEP)[ \t]+(?P<timeout>[0-9][0-9_.+a-z-]*)[ \t]+"
    rb"(?:ON[ \t]+[^\s]+[ \t]+)?CANCELLED\b[^\r\n]*?\bDUE TO TIME LIMIT\b"
    rb"|Detected[ \t]+[1-9]\d*[ \t]+oom[-_]kill events? in StepId=(?P<oom>[0-9][0-9_.+a-z-]*?)(?=\.[ \t]|\s|$))"
)


def _observe_selected(
    state: dict[str, Any], spec: dict[str, Any], offset: int, complete: bytes,
) -> None:
    line = state.get("observed_complete_lines", 0) + 1
    state["observed_complete_lines"] = line - 1 + complete.count(b"\n")
    cursor = 0
    starts = state.get("starts", [0])
    segment = spec.get("segment_index")
    if segment is None:
        segment = len(starts) - 1
    if type(segment) is not int or not 0 <= segment < len(starts):
        return
    start = starts[segment]
    stop = starts[segment + 1] if segment + 1 < len(starts) else offset + len(complete)
    if stop <= offset:
        return
    record = state.get("selected_observations")
    if not record or record["segment"] != segment:
        record = state["selected_observations"] = dict(
            segment=segment, start_byte=start, requested_steps=[], symptoms={},
        )
    for match in _FAILURE_LINES.finditer(complete, max(0, start - offset), stop - offset):
        line += complete.count(b"\n", cursor, match.start())
        cursor = match.start()
        tag = match.lastgroup
        if tag in ("gaussian", "orca"):
            if tag == spec["engine"] and "termination_byte" not in record:
                route = complete[match.end():match.end() + 1024].split(b"\n", 1)[0].strip()
                for step in _REQUESTED_STEP.findall(route):
                    label = step.decode().lower()
                    if label not in record["requested_steps"]:
                        record["requested_steps"].append(label)
        elif tag == "scheduler":
            # A line in a combined stdout file is not proof of task identity.
            # Retain each scheduler job/step separately and never turn it
            # into an engine termination or replace the parser's reason.
            if "normal_termination_byte" not in record:
                evidence = _SCHEDULER_LINE.match(complete, match.end(), min(stop - offset, match.end() + 512))
                if evidence:
                    code = "time_limit" if evidence["timeout"] else "oom_kill"
                    job = (evidence["timeout"] or evidence["oom"]).decode()
                    notices = record.setdefault("scheduler_notices", {})
                    if len(notices) < 16:
                        notices.setdefault(code + ":" + job, dict(
                            code=code, job_or_step=job, start_byte=offset + match.start(tag),
                            task_binding="unverified_log_text", line=line,
                        ))
                    elif code + ":" + job not in notices:
                        record["scheduler_notices_truncated"] = True
        elif tag == "normal":
            record["normal_termination_line"] = line
            record["normal_termination_byte"] = offset + match.start()
        elif tag == "terminal" and "termination_byte" not in record:
            tail = complete[match.end():match.end() + 512].split(b"\n", 1)[0]
            if ((match[tag].lower().startswith(b"orca") and spec["engine"] != "orca")
                    or (spec["engine"] == "orca" and tail.strip().lower().startswith(b"via lnk1e"))):
                continue
            record["termination_line"] = line
            record["termination_byte"] = offset + match.start(tag)
            module = re.search(rb"(?i)\b(l\d+\.exe)\b", tail) if spec["engine"] == "gaussian" else (
                re.match(rb"(?i)[ \t]+in[ \t]+([a-z][\w-]*)\b", tail)
            )
            if module:
                record["reported_module"] = module[1].decode()
        elif tag and "termination_byte" not in record and "normal_termination_byte" not in record:
            if tag == "gaussian_scf_criterion" and spec["engine"] != "gaussian":
                continue
            code = {
                "step_limit_gaussian": "optimization_step_limit",
                "gaussian_scf_criterion": "scf_convergence",
            }.get(tag, tag)
            record["symptoms"].setdefault(code, dict(
                code=code, line=line, marker=match[tag][:180].decode(), start_byte=offset + match.start(tag),
            ))


class SegmentReview:
    """Collect a review from verified blocks while progress locates the segment."""

    def __init__(self, reader, path, spec, metrics):
        self.reader = reader
        self.path = path
        self.level = spec["level"]
        self.evidence = spec.get("include_evidence", False)
        self.selected = spec.get("segment_index")
        self.metrics = metrics
        self.start = self.stop = None

    def consume(self, offset, data, starts):
        index = len(starts) - 1 if self.selected is None else self.selected
        if type(index) is not int or not 0 <= index < len(starts):
            return
        start = starts[index]
        stop = offset + len(data)
        if index + 1 < len(starts):
            stop = min(stop, starts[index + 1])
        if stop <= max(start, offset):
            return
        if self.start != start:
            self.start = self.stop = start
            self.digest = hashlib.sha256()
            self.reader_state = self.reader(
                self.path, b"", summary_level=self.level, summary_evidence=self.evidence, review_stream=True,
            )
            self.error = None
        if self.stop != max(start, offset):
            return
        block = data[self.stop - offset:stop - offset]
        self.stop = stop
        self.digest.update(block)
        self.metrics["inline_review_bytes"] = self.metrics.get("inline_review_bytes", 0) + len(block)
        if self.error is None:
            try:
                self.reader_state.consume(block)
            except (ValueError, IndexError, OverflowError) as exc:
                self.error = exc

    def result(self):
        if self.error is not None:
            raise self.error
        return self.reader_state.result(), self.digest.hexdigest()


class RevisionBlocks:
    """Track the digest of each fixed-size window read from an ordinary file."""

    def __init__(self):
        self.complete = []
        self.digest = hashlib.sha256()
        self.used = 0

    def consume(self, block):
        data = memoryview(block)
        while data:
            length = min(len(data), REVISION_BLOCK_BYTES - self.used)
            self.digest.update(data[:length])
            self.used += length
            data = data[length:]
            if self.used == REVISION_BLOCK_BYTES:
                self.complete.append(self.digest.hexdigest())
                self.digest = hashlib.sha256()
                self.used = 0

    def fingerprints(self):
        return [*self.complete, self.digest.hexdigest()] if self.used else self.complete


def revision_window(previous, current, old_size, size):
    shared = min(old_size, size)
    # Compare a final partial block only when its length did not change.
    end = (shared + (REVISION_BLOCK_BYTES - 1 if old_size == size else 0)) // REVISION_BLOCK_BYTES
    changed = [
        index for index, (old, new) in enumerate(zip(previous[:end], current[:end], strict=True))
        if old != new
    ]
    if not changed:
        return None
    return dict(start_byte=changed[0] * REVISION_BLOCK_BYTES,
                end_byte_exclusive=min(size, (changed[-1] + 1) * REVISION_BLOCK_BYTES))


def stamp(stream):
    if isinstance(stream, Parts):
        return stream.signature
    s = os.fstat(stream.fileno())
    return [s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns]


class Parts:
    """Ordered, separately sealed files. Never trust a digest until read and checked."""

    def __init__(self, files, parts):
        self.files = files
        self.position = 0
        self.rows = []
        self.starts = []
        self.hash = hashlib.sha256()
        size = 0
        for part in parts:
            with files.open_binary(part["path"]) as src:
                stat = stamp(src)
            if not stat[2]:
                raise ValueError("empty_log_part")
            self.starts.append(size)
            self.rows.append([part["path"], part["sha256"], stat, size])
            size += stat[2]
        self.signature = ["parts", 1, size, self.rows]
        self.validate = True

    def tell(self):
        return self.position

    def seek(self, position):
        self.position = position

    def read(self, n):
        if not n or self.position >= self.signature[2]:
            return b""
        data = bytearray()
        end = self.position + n
        first = bisect_right(self.starts, self.position) - 1
        for index in range(first, len(self.rows)):
            path, digest, stat, start = self.rows[index]
            length = min(end, start + stat[2]) - self.position
            with self.files.open_binary(path) as src:
                src.seek(self.position - start)
                block = src.read(length)
                if len(block) != length or stamp(src) != stat:
                    raise ValueError("source_changed_during_analysis_read")
            self.position += length
            data.extend(block)
            if self.validate:
                self.hash.update(block)
                if self.position == start + stat[2]:
                    if self.hash.hexdigest() != digest:
                        raise ValueError("part_digest_mismatch")
                    self.hash = hashlib.sha256()
            if self.position == end:
                break
        return bytes(data)


@contextmanager
def opened(files, spec):
    if "parts" in spec:
        parts = spec["parts"]
        if (
            not parts
            or spec["path"] != parts[0]["path"]
            or len({p["path"] for p in parts}) != len(parts)
        ):
            raise ValueError("ordered_unique_parts_starting_at_path_required")
        yield Parts(files, parts)
    else:
        with files.open_binary(spec["path"]) as stream:
            yield stream


def review_blocks(read, length, metrics):
    pending = b""
    while length:
        block = read(min(length, PROGRESS_BLOCK_BYTES))
        if not block:
            raise ValueError("source_changed_during_analysis_read")
        metrics["final_review_bytes"] += len(block)
        length -= len(block)
        data = pending + block
        cut = data.rfind(b"\n") + 1
        pending = data[cut:]
        if cut:
            yield data[:cut]
        if len(pending) > 4194304:
            raise ValueError("oversized_unterminated_line")
    if pending:
        yield pending


def snapshot(files, cache, reader, version, spec, refresh):
    path = spec["path"]
    budget = spec.get("read_budget_bytes")
    if budget is not None and (type(budget) is not int or budget < 0):
        raise ValueError("nonnegative_integer_read_budget_required")
    key = identity(
        [
            version,
            path,
            spec["engine"],
            spec["level"],
            spec.get("segment_index"),
            "parts" if "parts" in spec else "file",
            spec.get("include_evidence", False),
            "poll.v14",
        ]
    )
    target = cache / (key + ".json")
    old = {}
    mode = "refresh" if refresh else "cold"
    if not refresh:
        try:
            entry = json.loads(target.read_bytes())
            if entry["key"] != key or identity(entry["payload"]) != entry["checksum"]:
                raise ValueError("checksum")
            old = entry["payload"]
        except FileNotFoundError:
            pass
        except (ValueError, KeyError, TypeError, RecursionError):
            mode = "damaged_cache"
    with opened(files, spec) as stream:
        before = stamp(stream)
        size = before[2]
        io = dict(
            read_bytes=0, parsed_bytes=0, final_review_bytes=0,
            progress_chunks=0, review_passes=0, review_scanned_bytes=0,
        )
        # Large files have an inline review. Keep raw bytes only for a short
        # latest job and for a pending job that can resume from a sealed part.
        buffer_limit = min(REVIEW_BUFFER_LIMIT, PENDING_REVIEW_LIMIT) if size > REVIEW_BUFFER_LIMIT else size
        buffer_start = size - buffer_limit
        review_buffer = bytearray()
        review = SegmentReview(reader, path, spec, io) if size > REVIEW_BUFFER_LIMIT else None
        fingerprints = None if isinstance(stream, Parts) else RevisionBlocks()
        revision_blocks = None

        def read_block(length):
            if budget is not None and io["read_bytes"] + length > budget:
                raise InterruptedError("molecular_read_budget_exhausted")
            block = stream.read(length)
            io["read_bytes"] += len(block)
            return block

        def read_for_progress(length, prefetched=None):
            offset = stream.tell()
            if prefetched is None:
                block = read_block(length)
            else:
                block = prefetched
                stream.seek(offset + len(block))
            if offset == 0 and block.startswith(b"\x1f\x8b"):
                raise ValueError("compressed_log_requires_plain_text")
            if fingerprints is not None:
                fingerprints.consume(block)
            if stream.tell() > buffer_start:
                review_buffer.extend(block[max(0, buffer_start - offset):])
            return block

        if before == old.get("stamp"):
            state = old["state"]
            row = old["row"]
            mode = "unchanged"
        else:
            h = hashlib.sha256()
            state = {}
            checkpoint = None
            prefetched = None
            preview = None
            previous = old.get("stamp")
            if previous:
                if isinstance(stream, Parts) and previous[:2] == before[:2]:
                    if stream.rows[: len(previous[3])] == previous[3]:
                        state = old["state"]
                        stream.seek(previous[2])
                        mode = "append"
                        io["verified_prefix_bytes"] = previous[2]
                    else:
                        mode = "parts_changed"
                        saved = old.get("checkpoint")
                        if saved and stream.rows[:saved["part_count"]] == previous[3][:saved["part_count"]]:
                            state = saved["state"]
                            stream.seek(saved["offset"])
                            mode = "parts_resume"
                            io["verified_prefix_bytes"] = saved["offset"]
                elif previous[:2] != before[:2]:
                    mode = "replacement"
                elif previous[2] > size:
                    mode = "truncated"
                elif previous[2] == size:
                    # An in-place rewrite cannot contain an appended suffix. Hash and
                    # rebuild together instead of hashing first and rereading on mismatch.
                    mode = "same_size_recheck"
                else:
                    remaining = previous[2]
                    prior_state = old["state"]
                    capture_prefix = review is not None and old["row"]["progress"]["termination"] != "normal"
                    growth = size - remaining
                    if capture_prefix and spec.get("segment_index") is None and growth <= PROGRESS_BLOCK_BYTES:
                        stream.seek(remaining)
                        prefetched = read_block(growth)
                        if len(prefetched) != growth:
                            raise ValueError("source_changed_during_analysis_read")
                        stream.seek(0)
                        candidate = bytes.fromhex(prior_state.get("partial", "")) + prefetched
                        complete = candidate[:candidate.rfind(b"\n") + 1]
                        try:
                            if complete:
                                preview = reader(path, complete, progress_state=deepcopy(prior_state))
                                preview.pop("partial", None)
                                preview.pop("pending_review_bytes", None)
                            candidate_state = preview if preview is not None else prior_state
                            capture_prefix = (
                                candidate_state["progress"]["termination"] == "normal"
                                and candidate_state.get("start", 0) == prior_state.get("start", 0)
                            )
                        except (ValueError, KeyError, IndexError, OverflowError):
                            pass  # The verified replay will determine the outcome.
                    prefix_pending = b""
                    previous_blocks = old.get("revision_blocks", ())
                    checked_blocks = 0
                    while remaining:
                        offset = stream.tell()
                        block = read_for_progress(min(remaining, REVISION_BLOCK_BYTES))
                        if not block:
                            raise ValueError("source_changed_during_analysis_read")
                        if len(fingerprints.complete) > checked_blocks:
                            if (
                                checked_blocks < len(previous_blocks)
                                and fingerprints.complete[checked_blocks] != previous_blocks[checked_blocks]
                            ):
                                break  # A known mismatch already requires rebuilding from the start.
                            checked_blocks += 1
                        h.update(block)
                        if capture_prefix:
                            data = prefix_pending + block
                            cut = data.rfind(b"\n") + 1
                            if cut:
                                review.consume(offset - len(prefix_pending), data[:cut], prior_state.get("starts", [0]))
                            prefix_pending = data[cut:]
                            if len(prefix_pending) > 4194304:
                                # The changed prefix will be checked on the cold replay.
                                capture_prefix = False
                        remaining -= len(block)
                    if not remaining and h.hexdigest() == old["row"]["sha256"]:
                        state = old["state"]
                        mode = "append"
                    else:
                        mode = "prefix_changed"
                        prefetched = None
                        preview = None
                        h = hashlib.sha256()
                        fingerprints = RevisionBlocks()
                        review_buffer.clear()
                        if review is not None:
                            review = SegmentReview(reader, path, spec, io)
                        stream.seek(0)
            pending = bytes.fromhex(state.pop("partial", ""))
            saved_review = state.pop("pending_review_bytes", "")
            checkpoint_offset = stream.starts[-1] if isinstance(stream, Parts) else 0
            # Sealed prefixes can be reused without any source reads.
            if not review_buffer:
                buffer_start = max(stream.tell(), buffer_start)
            while stream.tell() < size:
                offset = stream.tell()
                if checkpoint_offset and offset == checkpoint_offset:
                    checkpoint = {
                        "part_count": len(stream.rows) - 1,
                        "offset": offset,
                        "state": {**deepcopy(state), "partial": pending.hex()},
                    }
                stop = checkpoint_offset if offset < checkpoint_offset else size
                block = read_for_progress(min(stop - offset, PROGRESS_BLOCK_BYTES), prefetched)
                prefetched = None
                if not block:
                    raise ValueError("source_changed_during_analysis_read")
                h.update(block)
                data = pending + block
                cut = data.rfind(b"\n") + 1
                pending = data[cut:]
                if len(pending) > 4194304:
                    raise ValueError("oversized_unterminated_line")
                if cut:
                    complete = data[:cut]
                    state = preview if preview is not None else reader(path, complete, progress_state=state)
                    preview = None
                    _observe_selected(state, spec, stream.tell() - len(data), complete)
                    if review is not None:
                        review.consume(stream.tell() - len(data), complete, state.get("starts", [0]))
                    io["parsed_bytes"] += cut
                    io["progress_chunks"] += 1
            state["partial"] = pending.hex()
            if review is not None and pending:
                review.consume(size - len(pending), pending, state.get("starts", [0]))
            if mode == "same_size_recheck" and h.hexdigest() != old["row"]["sha256"]:
                mode = "prefix_changed"
            if fingerprints is not None:
                revision_blocks = fingerprints.fingerprints()
                if previous and "revision_blocks" in old:
                    changed = revision_window(old["revision_blocks"], revision_blocks, previous[2], size)
                    if changed is not None:
                        io["changed_window"] = changed
            p = state.get("progress", {"termination": "pending", "segment": 0})
            current_start = state.get("start", 0)
            # Only unchanged sealed parts can reuse the bytes of an unfinished review.
            if mode == "append" and isinstance(stream, Parts) and saved_review and buffer_start == previous[2]:
                prefix = bytes.fromhex(saved_review)
                prefix_start = buffer_start - len(prefix)
                if size - prefix_start <= REVIEW_BUFFER_LIMIT:
                    review_buffer = bytearray(prefix) + review_buffer
                    buffer_start = prefix_start
            if p["termination"] == "pending" and current_start >= buffer_start and size - current_start <= PENDING_REVIEW_LIMIT:
                state["pending_review_bytes"] = bytes(review_buffer[current_start - buffer_start:]).hex()
            row = dict(
                sha256=h.hexdigest(),
                bytes=size,
                reader=version,
                progress=p,
                status="blocked",
                partial_bytes=len(pending),
                scientifically_qualified=False,
            )
            selected = spec.get("segment_index")
            if isinstance(stream, Parts):
                stream.validate = False
                row.pop("sha256")
                row["parts"] = spec["parts"]
                row["manifest_sha256"] = identity(spec["parts"])
            try:
                if selected is not None and (
                    type(selected) is not int or not 0 <= selected <= p["segment"]
                ):
                    raise ValueError("segment_index_out_of_range")
                if Path(path).suffix.lower() in {".hess", ".fchk", ".fch"}:
                    raise ValueError("text_output_required")
                stop = size
                if selected is None or selected == p["segment"]:
                    if p.get("scan_failure"):
                        raise ValueError("optimization_or_scan_failed")
                    if pending.strip():
                        raise ValueError("partial_line_pending")
                    if p["termination"] != "normal":
                        raise ValueError(p.get("reason", "normal_termination_pending"))
                    stream.seek(state.get("start", 0))
                    selected = None
                else:
                    row["progress_scope"] = "latest_segment_only"
                    starts = state["starts"]
                    stream.seek(starts[selected])
                    next_start = starts[selected + 1]
                    stop = state.get("historical_ends", {}).get(str(next_start), next_start)
                window = [stream.tell(), stop]
                if state.get("review_window") == window:
                    result = state["review"]
                    io["review_reused"] = True
                else:
                    start = window[0]
                    options = {"summary_evidence": True} if spec.get("include_evidence") else {}
                    io["review_passes"] += 1
                    io["review_scanned_bytes"] += stop - start
                    if start >= buffer_start and stop - start <= REVIEW_BUFFER_LIMIT:
                        raw = bytes(review_buffer[start - buffer_start : stop - buffer_start])
                        io["buffered_review_bytes"] = len(raw)
                        if len(raw) != stop - start:
                            raise ValueError("source_changed_during_analysis_read")
                        segment_digest = hashlib.sha256(raw).hexdigest()
                        result = reader(path, raw, summary_level=spec["level"], scoped_segment=True, **options)
                    elif review is not None and [review.start, review.stop] == window:
                        result, segment_digest = review.result()
                    else:
                        digest = hashlib.sha256()

                        def blocks():
                            for block in review_blocks(read_block, stop - start, io):
                                digest.update(block)
                                yield block

                        result = reader(path, b"", summary_level=spec["level"], review_blocks=blocks(), **options)
                        segment_digest = digest.hexdigest()
                    result["segment"] = p["segment"] if selected is None else selected
                    result["reviewed_segment"] = {
                        "start_byte": start,
                        "end_byte_exclusive": stop,
                        "sha256": segment_digest,
                    }
                    state.update(review_window=window, review=result)
                row.update(result, status="available")
                row["reviewed_segment"] = {
                    **result["reviewed_segment"],
                    "historical": selected is not None,
                }
                # A normally terminated process can explicitly report an
                # unconverged SCF. Bind the marker only when this segment
                # has one SCF result, not an earlier optimization attempt.
                observed = state.get("selected_observations", {})
                if (spec["engine"] == "gaussian" and spec["level"] == "SCF"
                        and result.get("scf_energy_count") == 1
                        and "scf_convergence" in observed.get("symptoms", {})):
                    row["observed_energy_hartree"] = row.pop("energy_hartree")
                    row["status"] = "blocked"
                    raise ValueError("gaussian_scf_not_converged")
            except (ValueError, IndexError, OverflowError) as exc:
                row["reason"] = str(exc)
                observed = state.get("selected_observations", {})
                normal = "normal_termination_byte" in observed
                failed = "termination_byte" in observed
                symptoms = observed.get("symptoms", {})
                notices = observed.get("scheduler_notices", {})
                # ORCA can reach MaxIter and exit normally. Keep that
                # distinction, and don't invent an engine exit for an
                # incomplete scheduler-interrupted log.
                stopped = normal and row["reason"] in {
                    "orca_optimization_not_converged", "gaussian_scf_not_converged", "orca_scf_not_converged",
                } and symptoms
                if (failed and not normal) or (stopped and not failed) or (not normal and notices):
                    row["failure_evidence"] = {
                        **observed, "scope": "selected_segment",
                        "termination": "normal" if normal else "error" if failed else "unconfirmed",
                        "symptoms": sorted(symptoms.values(), key=lambda item: item["start_byte"]),
                        "historical": observed["segment"] != p["segment"],
                    }
                    if notices:
                        row["failure_evidence"]["scheduler_notices"] = sorted(
                            notices.values(), key=lambda item: item["start_byte"],
                        )
        with opened(files, spec) as current:
            if stamp(stream) != before or stamp(current) != before:
                raise ValueError("source_changed_during_analysis_read")
    if mode != "unchanged":
        payload = dict(stamp=before, state=state, row=row)
        if revision_blocks is not None:
            payload["revision_blocks"] = revision_blocks
        if checkpoint is not None:
            payload["checkpoint"] = checkpoint
        ProjectFieldStore._write_cache(
            target, dict(key=key, payload=payload, checksum=identity(payload))
        )
    prior = old.get("row", {}).get("progress", {})
    p = row["progress"]
    delta = {}
    if mode in ("append", "unchanged") and prior.get("segment") == p["segment"]:
        for field in ("energy_count", "frequency_count", "scan_energy_count"):
            if field in p:
                delta[field] = p[field] - prior.get(field, 0)
        if prior.get("energy_trend_hartree") and p.get("energy_trend_hartree"):
            delta["energy_hartree"] = (
                p["energy_trend_hartree"][-1] - prior["energy_trend_hartree"][-1]
            )
    return dict(row, io=dict(io, mode=mode), delta=delta, parser_reused=mode == "unchanged")
