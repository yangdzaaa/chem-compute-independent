from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest
from chem_compute_core.monitor_trend import ObservationSample, StallSeverity
from chem_compute_ops.fenced_lease_store import InMemoryFencedLeaseStore
from chem_compute_ops.redis_fenced_lease import RedisFencedLeaseStore

from .test_redis_fenced_lease_atomicity import _AtomicListRedis


@pytest.fixture(params=["redis", "memory"])
def history(request):
    if request.param == "redis":
        return RedisFencedLeaseStore(client=_AtomicListRedis(), key_prefix="history")
    return InMemoryFencedLeaseStore()


def test_replayed_observation_does_not_advance_stall_threshold(history):
    scope = {"campaign_id": "campaign", "task_key": "work"}
    stamp = datetime(2026, 1, 1, tzinfo=UTC)
    first = ObservationSample(
        observed_at=stamp, observation_sha256="a" * 64, progress_marker="ionic-1"
    )
    for _ in range(3):
        history.record_observation(**scope, sample=first)
    result = history.evaluate_stall(**scope, threshold=3)
    assert result.window_size == 1 and result.severity != StallSeverity.STALLED
    second = first.model_copy(update={"observed_at": stamp + timedelta(seconds=1)})
    third = first.model_copy(update={"observed_at": stamp + timedelta(seconds=2)})
    history.record_observation(**scope, sample=second)
    assert history.record_observation(**scope, sample=first).samples == (first, second)
    history.record_observation(**scope, sample=third)
    assert history.evaluate_stall(**scope, threshold=3).severity == StallSeverity.STALLED


def test_history_resize_trims_without_losing_new_samples(history):
    scope = {"campaign_id": "campaign", "task_key": "work"}
    samples = [
        ObservationSample(
            observed_at=datetime(2026, 1, 1, tzinfo=UTC) + timedelta(seconds=i),
            observation_sha256="a" * 64,
            progress_marker=f"step-{i}",
        )
        for i in range(5)
    ]
    for sample in samples[:4]:
        history.record_observation(**scope, sample=sample, max_samples=4)
    replay = history.record_observation(**scope, sample=samples[3], max_samples=2)
    assert replay.samples == tuple(samples[2:4])
    assert history.evaluate_stall(**scope).window_size == 2
    resized = history.record_observation(**scope, sample=samples[4], max_samples=2)
    assert resized.samples == tuple(samples[-2:])
    assert history.evaluate_stall(**scope).window_size == 2
