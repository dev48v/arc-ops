"""The queue, the visibility timeout, and the beliefs it keeps about both."""

from __future__ import annotations

from arc_ops.levels.l7_queues.broker import Broker, Message, redelivery_floor
from arc_ops.levels.l7_queues.work import by_id, corpus, corpus_stats


def _broker(**kwargs):
    base = {"lease_seconds": 30, "max_redeliveries": 5}
    base.update(kwargs)
    b = Broker(**base)
    b.submit_all()
    return b


def test_submitting_the_corpus_queues_one_message_per_task():
    b = _broker()
    assert len(b.pending) == len(corpus())
    assert all(m.delivery == 1 for m in b.pending)


def test_fifo_hands_out_the_corpus_in_index_order():
    b = _broker()
    assert [b.take(0, 0).task_id for _ in range(5)] == ["t000", "t001", "t002",
                                                        "t003", "t004"]


def test_taking_a_message_starts_a_lease():
    b = _broker()
    message = b.take(3, 100)
    lease = b.leases[message.task_id]
    assert lease.worker == 3 and lease.started == 100 and lease.expires == 130


def test_a_lease_free_broker_starts_no_lease_at_all():
    b = _broker(lease_seconds=0)
    b.take(0, 0)
    assert b.leasing is False
    assert b.leases == {}
    assert b.expire(10 ** 6) == []


def test_an_empty_queue_hands_out_nothing():
    b = Broker(lease_seconds=30, max_redeliveries=5)
    assert b.take(0, 0) is None


def test_acking_removes_the_lease_and_says_it_was_there():
    b = _broker()
    message = b.take(0, 0)
    assert b.ack(message.task_id) is True
    assert b.ack(message.task_id) is False


def test_an_expired_lease_is_requeued_with_a_higher_delivery_count():
    b = _broker()
    message = b.take(0, 0)
    requeued = b.expire(30)
    assert [m.task_id for m in requeued] == [message.task_id]
    assert requeued[0].delivery == 2
    assert b.pending[-1] == requeued[0]


def test_a_lease_does_not_expire_early():
    b = _broker()
    b.take(0, 0)
    assert b.expire(29) == []
    assert b.expire(30) != []


def test_a_message_past_the_limit_is_dead_lettered_rather_than_requeued():
    b = Broker(lease_seconds=10, max_redeliveries=2)
    b.pending.append(Message("t000", 3))
    b.take(0, 0)
    assert b.expire(10) == []
    assert [m.task_id for m in b.dead_letters] == ["t000"]


def test_the_redelivery_counter_only_counts_second_and_later_deliveries():
    b = _broker()
    b.take(0, 0)
    b.expire(30)
    assert b.redeliveries == 0
    b.pending = [m for m in b.pending if m.delivery > 1]
    b.take(0, 31)
    assert b.redeliveries == 1


def test_the_deepest_delivery_is_tracked():
    b = Broker(lease_seconds=5, max_redeliveries=10)
    b.pending.append(Message("t000", 4))
    b.take(0, 0)
    assert b.deepest_delivery == 4


def test_nack_bounces_the_message_and_raises_its_delivery_count():
    b = _broker()
    message = b.take(0, 0)
    again = b.nack(message.task_id, message.delivery)
    assert again is not None and again.delivery == 2
    assert b.nacks == 1
    assert message.task_id not in b.leases


def test_nack_past_the_limit_dead_letters():
    b = Broker(lease_seconds=30, max_redeliveries=2)
    assert b.nack("t000", 3) is None
    assert len(b.dead_letters) == 1


def test_fair_share_rotates_across_the_tenants_present():
    b = _broker(scheduler="fair")
    index = by_id()
    seen = [index[b.take(0, 0).task_id].tenant for _ in range(8)]
    assert len(set(seen[:4])) == 4


def test_fifo_does_not_rotate():
    b = _broker(scheduler="fifo")
    index = by_id()
    seen = [index[b.take(0, 0).task_id].tenant for _ in range(4)]
    assert len(set(seen)) < 4 or seen == [index["t%03d" % i].tenant for i in range(4)]


def test_expire_returns_leases_in_a_defined_order():
    b = _broker()
    for worker in range(4):
        b.take(worker, 0)
    first = [m.task_id for m in b.expire(30)]
    assert first == sorted(first)


def test_the_broker_report_holds_only_beliefs_about_messages():
    b = _broker()
    b.take(0, 0)
    report = b.report()
    for key in ("deliveries", "redeliveries", "expiries", "dead_letters",
                "deepest_delivery", "max_inflight", "outstanding_leases",
                "queue_depth", "nacks"):
        assert key in report
    assert "lost_updates" not in report
    assert "duplicate_applies" not in report


def test_the_in_flight_high_water_mark_is_kept():
    b = _broker()
    for worker in range(4):
        b.take(worker, 0)
    assert b.report()["max_inflight"] == 4


def test_empty_means_nothing_pending_and_nothing_outstanding():
    b = Broker(lease_seconds=30, max_redeliveries=5)
    assert b.empty() is True
    b.submit_all()
    assert b.empty() is False


def test_the_redelivery_floor_is_the_tasks_slower_than_the_lease():
    assert redelivery_floor(0) == 0
    assert redelivery_floor(30) == 46
    assert redelivery_floor(corpus_stats()["max_service"]) == 0


def test_the_redelivery_floor_owes_nothing_to_the_crash_rate():
    """It is a property of the service-time distribution and only that."""
    assert redelivery_floor(18) == sum(1 for t in corpus() if t.service > 18)
