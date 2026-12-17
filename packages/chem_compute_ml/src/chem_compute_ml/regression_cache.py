"""Bounded, checked process-local storage for immutable regression results."""

import json
from collections import OrderedDict
from concurrent.futures import Future
from hashlib import sha256
from threading import Lock

from chem_compute_ml.matrix_regression import digest


class RegressionCache:
    _MAX_BYTES = 8 * 1024 * 1024

    def __init__(self):
        self._reports = OrderedDict()
        self._pending = {}
        self._discard_pending = set()
        self._lock = Lock()

    def resolve(self, key, compute, policy):
        if policy == "bypass":
            result = compute()
            return result, digest(result), "bypassed"
        saved, pending, owner = self._lookup(key, policy)
        if saved is not None:
            payload, checksum, payload_sha = saved
            try:
                return self._decode(payload, payload_sha), checksum, "hit"
            except (ValueError, TypeError):
                with self._lock:
                    if self._reports.get(key) is saved:
                        self._reports.pop(key)
                return self.resolve(key, compute, policy)
        if not owner:
            payload, checksum, payload_sha = pending.result()
            return self._decode(payload, payload_sha), checksum, "coalesced"

        try:
            result = compute()
            checksum = digest(result)
            payload = json.dumps(result, allow_nan=False).encode()
            stored = (payload, checksum, sha256(payload).digest())
            status = "refreshed" if policy == "refresh" else "miss"
            with self._lock:
                if key in self._discard_pending:
                    self._discard_pending.remove(key)
                    status = "discarded"
                elif len(payload) <= self._MAX_BYTES:
                    self._reports[key] = stored
                    self._reports.move_to_end(key)
                    while (
                        len(self._reports) > 4
                        or sum(len(saved[0]) for saved in self._reports.values()) > self._MAX_BYTES
                    ):
                        self._reports.popitem(last=False)
                else:
                    self._reports.pop(key, None)
                    status = "result_too_large"
                pending.set_result(stored)
                self._pending.pop(key)
            return result, checksum, status
        except BaseException as exc:
            with self._lock:
                pending.set_exception(exc)
                self._pending.pop(key)
                self._discard_pending.discard(key)
            raise

    @staticmethod
    def _decode(payload, checksum):
        if sha256(payload).digest() != checksum:
            raise ValueError("cached_regression_digest_mismatch")
        return json.loads(payload)

    def _lookup(self, key, policy):
        with self._lock:
            if policy in {"refresh", "discard"}:
                self._reports.pop(key, None)
            if policy == "discard":
                self._discard_pending.add(key)
            pending = self._pending.get(key)
            if pending is not None:
                return None, pending, False
            saved = self._reports.get(key) if policy == "use" else None
            if saved is not None:
                self._reports.move_to_end(key)
                return saved, None, False
            pending = self._pending[key] = Future()
            return None, pending, True
