"""Exercise failure boundaries between JetStream and the effect receipt store."""

import asyncio
from datetime import UTC, datetime, timedelta

import pytest

from . import test_nats_event_consumer as support


def _scenario(monkeypatch):
    profile = support._broker_profile()
    consumer = support._consumer_profile(profile)
    message, resolver = support._message_and_resolver(profile)
    bus = support._FakeJetStream(messages=[message])
    handler = support._Handler(consumer)
    store = support._EffectReceiptStore(consumer.effect_receipt_store_ref)
    adapter = support._new_adapter(
        profile, consumer, bus, handler, store, resolver, monkeypatch
    )
    start = support._run_request(profile, consumer, support._start_ticket(consumer), max_messages=1)
    undo = support._rollback_request(
        profile, consumer, authorization_ticket=support._rollback_ticket(consumer)
    )
    return adapter, start, undo, bus, handler, store, message


@pytest.mark.parametrize("unknown", [False, True])
def test_same_config_different_consumer_is_not_owned(monkeypatch, unknown):
    adapter, start, undo, bus, *_ = _scenario(monkeypatch)
    info = bus.consumer_info
    when = datetime.now(UTC)

    async def previous(*args, **kwargs):
        result = await info(*args, **kwargs)
        result.created = when
        return result

    monkeypatch.setattr(bus, "consumer_info", previous)
    assert asyncio.run(adapter.run(start)).consumer_created
    when = None if unknown else when + timedelta(seconds=1)
    rollback = asyncio.run(adapter.rollback(undo))
    assert rollback.status == "conflict"
    assert "created_consumer_identity_mismatch" in rollback.blockers
    assert not rollback.consumer_deleted and bus.delete_calls == 0


@pytest.mark.parametrize("point", ["lookup", "lost_commit", "ack"])
def test_redelivery_after_transient_failure_runs_handler_once(monkeypatch, point):
    adapter, start, _, bus, handler, store, message = _scenario(monkeypatch)
    persist = store.put_if_absent

    async def fail(*args):
        if point == "lost_commit":
            await persist(*args)
        raise OSError("lost reply")

    with monkeypatch.context() as patch:
        if point == "ack":
            patch.setattr(message, "ack", fail)
        else:
            patch.setattr(store, "get" if point == "lookup" else "put_if_absent", fail)
        result = asyncio.run(adapter.run(start))
    assert result.status == "failed" and result.connection_closed
    assert result.messages_fetched == 1 and result.messages_acked == 0
    assert result.messages_naked == int(point != "ack")
    assert not message.acked
    message.metadata.num_delivered = 2
    bus.subscription = support._FakeSubscription([message])
    replay = asyncio.run(adapter.run(start))
    assert replay.messages_acked == 1 and replay.status == "completed"
    assert replay.messages_deduplicated == int(point != "lookup")
    assert len(handler.calls) == len(store.receipts) == 1
    assert not replay.acknowledgement_is_scientific_success


@pytest.mark.parametrize("field", ["sequence", "attempt"])
def test_nonpositive_delivery_counters_are_naked(monkeypatch, field):
    adapter, start, _, _, handler, store, message = _scenario(monkeypatch)
    if field == "sequence":
        message.metadata.sequence.stream = 0
    else:
        message.metadata.num_delivered = 0
    result = asyncio.run(adapter.run(start))
    assert result.messages_naked == 1 and result.messages_acked == 0
    assert result.failure_class == "invalid_consumer_message_metadata"
    assert not handler.calls and not store.receipts


def test_same_adapter_cannot_close_active_delivery(monkeypatch):
    adapter, start, undo, _, handler, _, _ = _scenario(monkeypatch)
    original = handler.handle
    nested = []

    async def overlap(*args):
        nested.append(await adapter.run(start))
        nested.append(await adapter.rollback(undo))
        return await original(*args)

    monkeypatch.setattr(handler, "handle", overlap)
    receipt = asyncio.run(adapter.run(start))
    assert receipt.status == "completed" and receipt.connection_closed
    assert [result.status for result in nested] == ["conflict", "conflict"]
    assert all(result.blockers == ("consumer_runtime_busy",) for result in nested)
    assert asyncio.run(adapter.rollback(undo)).consumer_deleted
