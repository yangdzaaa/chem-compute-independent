"""Authorized isolated Redis acceptance for TASK-0175.

Proves provider-sensitive fenced-lease, history, stall, and warning behavior.
Does not promote capability, science, claims, or shared production Redis.
"""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from uuid import uuid4

import pytest
from chem_compute_core.fenced_lease import (
    FencedLeaseAcquireRequest,
    FencedLeaseKey,
    FencedLeaseReleaseRequest,
    FencedLeaseRenewRequest,
)
from chem_compute_core.monitor_trend import ObservationSample, StallSeverity, WarningAction
from chem_compute_ops.redis_fenced_lease import RedisFencedLeaseStore

URI_ENV = "CHEM_COMPUTE_TASK0175_REDIS_URL"
PREFIX_ENV = "CHEM_COMPUTE_TASK0175_REDIS_PREFIX"
NOW = datetime(2026, 7, 21, 15, 0, tzinfo=UTC)


def _require_real_profile() -> tuple[str, str]:
    url = os.getenv(URI_ENV)
    prefix = os.getenv(PREFIX_ENV)
    if not url or not prefix or not prefix.rstrip(":").strip():
        pytest.skip("TASK-0175 isolated Redis acceptance profile is not configured")
    return url, f"{prefix}:{uuid4().hex}"


def test_redis_rejects_empty_normalized_namespace() -> None:
    with pytest.raises(ValueError, match="key_prefix"):
        RedisFencedLeaseStore(client=object(), key_prefix="::")


@pytest.mark.integration
def test_redis_cleanup_treats_namespace_as_literal() -> None:
    url, prefix = _require_real_profile()
    from redis import Redis

    with Redis.from_url(url) as client:
        own = prefix + "*:grant"
        sibling = prefix + "a:grant"
        store = RedisFencedLeaseStore(client=client, key_prefix=prefix + "*")
        assert client.msetnx({own: "mine", sibling: "sibling"})
        try:
            assert store.delete_namespace_keys() == 1
            assert client.mget(own, sibling) == [None, b"sibling"]
        finally:
            client.delete(own, sibling)


@pytest.mark.integration
def test_redis_wrong_type_cannot_reset_highest_token() -> None:
    url, prefix = _require_real_profile()
    from redis import Redis, ResponseError

    key = FencedLeaseKey(campaign_id="broken", task_key="task", owner_id="owner")
    with Redis.from_url(url) as client:
        store = RedisFencedLeaseStore(client=client, key_prefix=prefix)
        highest = store._highest_key(key.campaign_id, key.task_key)
        try:
            client.rpush(highest, "7")
            with pytest.raises(ResponseError, match="WRONGTYPE"):
                store.acquire(
                    FencedLeaseAcquireRequest(
                        key=key, requested_at=NOW, ttl_seconds=120, purpose="invalid state"
                    )
                )
            assert client.lrange(highest, 0, -1) == [b"7"]
            assert not client.exists(store._grant_key(key.campaign_id, key.task_key))
        finally:
            store.delete_namespace_keys()


@pytest.mark.integration
@pytest.mark.parametrize("pool_size", [2, 1])
def test_redis_replay_preserves_ttl_and_release_fences_old_token(pool_size: int) -> None:
    url, prefix = _require_real_profile()
    from redis import Redis

    key = FencedLeaseKey(campaign_id="replay", task_key="task", owner_id="owner")
    request = FencedLeaseAcquireRequest(key=key, requested_at=NOW, ttl_seconds=120, purpose="retry")
    with Redis.from_url(url, max_connections=pool_size) as client:
        store = RedisFencedLeaseStore(client=client, key_prefix=prefix)
        try:
            first = store.acquire(request)
            assert first.status == "acquired"
            grant_key = store._grant_key(key.campaign_id, key.task_key)
            # Simulate elapsed time without sleeping or relying on wall-clock precision.
            assert client.expire(grant_key, 90)
            replay = store.acquire(request)
            assert replay.status == "idempotent_replay" and replay.grant == first.grant
            assert 0 < client.ttl(grant_key) <= 90
            release = FencedLeaseReleaseRequest(
                key=key, fencing_token=1, requested_at=NOW + timedelta(seconds=31), reason="done"
            )
            assert store.release(release).status == "released"
            next_request = request.model_copy(update={"requested_at": NOW + timedelta(seconds=32)})
            second = store.acquire(next_request)
            assert second.grant and second.grant.fencing_token == 2
            assert store.release(release).failure_class == "stale_fencing_token"
            renewal = FencedLeaseRenewRequest(
                key=key,
                fencing_token=2,
                requested_at=NOW + timedelta(seconds=34),
                ttl_seconds=90,
            )
            renewed = store.renew(renewal)
            assert renewed.status == "renewed"
            assert client.expire(grant_key, 60)
            assert store.renew(renewal) == renewed
            assert 0 < client.ttl(grant_key) <= 60
            highest = store._highest_key(key.campaign_id, key.task_key)
            assert client.delete(highest) == 1
            with pytest.raises(ValueError, match="redis_lease_token_mismatch"):
                store.acquire(request.model_copy(update={"requested_at": NOW + timedelta(hours=1)}))
            assert not client.exists(highest)
            assert 0 < client.ttl(grant_key) <= 60
        finally:
            store.delete_namespace_keys()


@pytest.mark.integration
def test_task_0175_redis_fenced_lease_real_acceptance() -> None:
    url, prefix = _require_real_profile()
    store = RedisFencedLeaseStore.from_url(url=url, key_prefix=prefix)
    try:
        assert store.ping() is True
        print("TASK0175_REDIS_PING_OK")

        key_a = FencedLeaseKey(campaign_id="campaign.a", task_key="task.1", owner_id="owner.a")
        first = store.acquire(
            FencedLeaseAcquireRequest(
                key=key_a,
                requested_at=NOW,
                ttl_seconds=120,
                purpose="own monitor",
            )
        )
        assert first.status == "acquired"
        assert first.grant is not None
        assert first.grant.fencing_token == 1
        print("TASK0175_ACQUIRE_OK")

        key_b = FencedLeaseKey(campaign_id="campaign.a", task_key="task.1", owner_id="owner.b")
        blocked = store.acquire(
            FencedLeaseAcquireRequest(
                key=key_b,
                requested_at=NOW + timedelta(seconds=1),
                ttl_seconds=120,
                purpose="steal",
            )
        )
        assert blocked.status == "failed"
        assert blocked.failure_class == "lease_held_by_other_owner"
        print("TASK0175_OTHER_OWNER_BLOCKED")

        renewed = store.renew(
            FencedLeaseRenewRequest(
                key=key_a,
                fencing_token=1,
                requested_at=NOW + timedelta(seconds=2),
                ttl_seconds=120,
            )
        )
        assert renewed.status == "renewed"
        print("TASK0175_RENEW_OK")

        # Concurrent acquires on a free aggregate: exactly one winner token progression.
        free_key_1 = FencedLeaseKey(
            campaign_id="campaign.race", task_key="task.race", owner_id="owner.r1"
        )
        free_key_2 = FencedLeaseKey(
            campaign_id="campaign.race", task_key="task.race", owner_id="owner.r2"
        )

        def _race(owner_key: FencedLeaseKey) -> str:
            local = RedisFencedLeaseStore.from_url(url=url, key_prefix=prefix)
            try:
                decision = local.acquire(
                    FencedLeaseAcquireRequest(
                        key=owner_key,
                        requested_at=NOW + timedelta(seconds=3),
                        ttl_seconds=60,
                        purpose="race",
                    )
                )
                return (
                    decision.status
                    if decision.status != "failed"
                    else (decision.failure_class or "failed")
                )
            finally:
                local.close()

        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(_race, [free_key_1, free_key_2]))
        assert results.count("acquired") == 1
        assert results.count("lease_held_by_other_owner") == 1
        print("TASK0175_CONCURRENT_ACQUIRE_OK")

        # Fresh client sees persisted highest token / history.
        for index in range(3):
            store.record_observation(
                campaign_id="campaign.a",
                task_key="task.1",
                sample=ObservationSample(
                    observed_at=NOW + timedelta(seconds=10 + index),
                    observation_sha256=("a" if index == 0 else "b" if index == 1 else "c")
                    + "0" * 63,
                    progress_marker="ionic-1",
                    warning_codes=("OMP_WARN",),
                ),
            )
        fresh = RedisFencedLeaseStore.from_url(url=url, key_prefix=prefix)
        try:
            stall = fresh.evaluate_stall(campaign_id="campaign.a", task_key="task.1", threshold=3)
            assert stall.severity is StallSeverity.STALLED
            print("TASK0175_FRESH_CLIENT_HISTORY_OK")

            first_warn = fresh.notify_warning(
                campaign_id="campaign.a",
                task_key="task.1",
                warning_code="OMP_WARN",
                observed_at=NOW + timedelta(seconds=20),
                source_observation_sha256="a" + "0" * 63,
            )
            second_warn = fresh.notify_warning(
                campaign_id="campaign.a",
                task_key="task.1",
                warning_code="OMP_WARN",
                observed_at=NOW + timedelta(seconds=21),
                source_observation_sha256="a" + "0" * 63,
            )
            assert first_warn.action is WarningAction.EMIT
            assert second_warn.action is WarningAction.RATE_LIMITED
            print("TASK0175_WARNING_DEDUPE_OK")
        finally:
            fresh.close()

        deleted = store.delete_namespace_keys()
        assert deleted >= 1
        print("TASK0175_NAMESPACE_CLEANUP_OK")
    finally:
        try:
            store.delete_namespace_keys()
        finally:
            store.close()
