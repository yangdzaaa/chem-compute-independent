"""Bounded, checked process-local storage for immutable regression results."""

import json
from collections import OrderedDict
from collections.abc import Callable
from concurrent.futures import Future
from hashlib import sha256
from threading import Lock

from chem_compute_core.runtime_support import JsonDict

from chem_compute_ml.matrix_regression import digest

_Stored = tuple[bytes, str, bytes]


class RegressionCache:
    _MAX_BYTES = 8 * 1024 * 1024

    def __init__(self) -> None:
        self._reports: OrderedDict[str, _Stored] = OrderedDict()
        self._pending: dict[str, Future[_Stored]] = {}
        self._discard_pending: set[str] = set()
        self._lock = Lock()

    def resolve(
        self, key: str, compute: Callable[[], JsonDict], policy: str,
    ) -> tuple[JsonDict, str, str]:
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
        assert pending is not None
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
    def _decode(payload: bytes, checksum: bytes) -> JsonDict:
        if sha256(payload).digest() != checksum:
            raise ValueError("cached_regression_digest_mismatch")
        result: JsonDict = json.loads(payload)
        return result

    def _lookup(self, key: str, policy: str) -> tuple[_Stored | None, Future[_Stored] | None, bool]:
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
