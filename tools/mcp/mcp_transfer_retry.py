"""Budgeted retries for guarded read operations and downloads."""

import errno
import re
import subprocess
import time

from chem_mcp_shared import is_transient_ssh_disconnect


def checked_transfer_receipt(result, *, require_full_output=False):
    """Reject incomplete transport outcomes before using stdout or publishing files."""
    if not isinstance(result, dict) or not result.get("status"):
        return {"status": "failed", "failure_class": "transfer_receipt_missing", "artifacts": []}
    if result["status"] != "completed":
        return result
    code = result.get("exit_code", 0)
    if result.get("timed_out"):
        failure = "timeout"
    elif require_full_output and (result.get("stdout_truncated") or result.get("stderr_truncated")):
        failure = "transfer_receipt_truncated"
    elif type(code) is not int or code != 0 or result.get("failure_class") or result.get("blockers"):
        failure = result.get("failure_class") or "transport_failed"
    else:
        return result
    return {**result, "status": "failed", "failure_class": failure,
            "artifacts": [], "can_promote_to_success": False}


def read_failure(result):
    details = str(result.get("stderr") or "")
    guard = re.search(r"remote_transfer_read_block\|([a-z_]+)", details)
    if guard:
        code = guard[1]
        if code == "snapshot_source_changed":
            return "source_changed"
        if code in {"source_unresolved", "source_missing"}:
            return "source_missing"
        return "remote_read_policy"
    if re.search(
        r"permission denied|authentication failed|host key verification failed", details, re.I
    ):
        return "permission"
    if re.search(r"no space left on device|disk quota exceeded", details, re.I):
        return "local_storage_exhausted"
    if result.get("failure_class") == "timeout" or re.search(
        r"connection (?:timed out|timeout)|operation timed out", details, re.I
    ):
        return "timeout"
    if is_transient_ssh_disconnect(result) or re.search(
        r"connection (?:reset|closed|refused)|broken pipe|temporary failure in name resolution",
        details,
        re.I,
    ):
        return "temporarily_unavailable"
    return result.get("failure_class") or "transport_failed"


def attempt_read(run, remaining, *, retry_timeouts=False):
    """Bound idempotent I/O with one monotonic budget and short capped backoff."""
    for count in range(1, 4):
        try:
            result = checked_transfer_receipt(run(remaining()))
        except (TimeoutError, subprocess.TimeoutExpired):
            result = {"status": "failed", "failure_class": "timeout"}
        except ConnectionError:
            result = {"status": "failed", "failure_class": "temporarily_unavailable"}
        except OSError as exc:
            if exc.errno not in {errno.ENOSPC, errno.EDQUOT}:
                raise
            result = {"status": "failed", "failure_class": "local_storage_exhausted"}
        if result.get("status") == "completed":
            return {**result, "attempts": count}
        failure = read_failure(result)
        delay = 0.1 * 2 ** (count - 1)
        can_retry = failure == "temporarily_unavailable" or (
            retry_timeouts and failure == "timeout"
        )
        try:
            budget_allows_retry = remaining() > delay
        except TimeoutError:
            budget_allows_retry = False
            if can_retry and failure != "timeout":
                result = {**result, "last_transport_failure": failure}
                failure = "timeout"
        if count == 3 or not can_retry or not budget_allows_retry:
            status = (
                "timeout"
                if failure == "timeout"
                else "interrupted"
                if can_retry
                else result.get("status")
            )
            return {
                **result,
                "status": status,
                "failure_class": failure,
                "retryable": can_retry or failure == "timeout",
                "attempts": count,
            }
        time.sleep(delay)
