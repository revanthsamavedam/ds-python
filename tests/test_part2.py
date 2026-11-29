"""Tests for Part II (chapters 7-13). In-memory / tmp-dir state only."""

import calendar
import threading

import pytest

from dsys.part2_rate_limiter import (
    FixedWindowLimiter, GCRALimiter, RateLimiter, TokenBucketLimiter,
)
from dsys.part2_id_generator import (
    ClockRegressionError, SnowflakeGenerator, WorkerLeaseRegistry,
)
from dsys.part2_cache import (
    ConsistentHashRing, DistributedCache, LFUCache, LRUCache, jittered_ttl,
)
from dsys.part2_lock import FencedStore, LockService
from dsys.part2_queue import ConsumerGroup, MessageQueue
from dsys.part2_scheduler import Scheduler
from dsys.part2_notification import (
    CircuitBreaker, NotificationService, PermanentError, Preferences,
    TransientError, full_jitter_backoff as notify_backoff,
)


class FakeClock:
    """Controllable clock returning seconds; advance it by hand."""

    def __init__(self, start=0.0):
        self.now = float(start)

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


class FakeMsClock:
    """Controllable clock returning milliseconds since the Unix epoch."""

    def __init__(self, start_ms=0):
        self.now_ms = start_ms

    def __call__(self):
        return self.now_ms

    def set(self, ms):
        self.now_ms = ms


# ---------------------------------------------------------------- ch 7

def test_gcra_burst_then_shed():
    """GCRA: burst of 5 allowed at once, the 6th is shed with a wait."""
    clock = FakeClock(0.0)
    limiter = GCRALimiter(rate_per_second=5, burst=5, clock=clock)
    allowed = [limiter.allow("k").allowed for _ in range(5)]
    assert allowed == [True] * 5
    sixth = limiter.allow("k")
    assert sixth.allowed is False
    assert sixth.retry_after > 0


def test_gcra_sustained_rate_recovers():
    """GCRA: after one second at 5 req/s, a fresh burst of 5 is allowed."""
    clock = FakeClock(0.0)
    limiter = GCRALimiter(rate_per_second=5, burst=5, clock=clock)
    for _ in range(5):
        assert limiter.allow("k").allowed
    assert not limiter.allow("k").allowed
    clock.advance(1.0)
    assert [limiter.allow("k").allowed for _ in range(5)] == [True] * 5
    assert not limiter.allow("k").allowed


def test_fixed_window_doubles_across_boundary_but_gcra_does_not():
    """Book 7.4: fixed window admits 10 across an edge; GCRA admits 5."""
    clock = FakeClock(0.9)
    fixed = FixedWindowLimiter(rate_per_second=5, clock=clock)
    gcra = GCRALimiter(rate_per_second=5, burst=5, clock=clock)
    assert sum(fixed.allow("k").allowed for _ in range(5)) == 5
    assert sum(gcra.allow("k").allowed for _ in range(5)) == 5
    clock.advance(0.1)  # cross the 1 s boundary
    assert sum(fixed.allow("k").allowed for _ in range(5)) == 5  # 10 in 200 ms
    assert sum(gcra.allow("k").allowed for _ in range(5)) == 0


def test_token_bucket_burst_and_refill():
    """Token bucket: full burst up front, then 1 token per 200 ms at 5/s."""
    clock = FakeClock(0.0)
    bucket = TokenBucketLimiter(rate_per_second=5, burst=5, clock=clock)
    assert sum(bucket.allow("k").allowed for _ in range(5)) == 5
    assert not bucket.allow("k").allowed
    clock.advance(0.2)
    assert bucket.allow("k").allowed
    assert not bucket.allow("k").allowed


def test_fail_open_vs_fail_closed_when_store_down():
    """Book 7.6: general APIs fail open, auth/billing fail closed."""
    clock = FakeClock(0.0)
    open_limiter = RateLimiter(5, 5, fail_open=True, clock=clock)
    closed_limiter = RateLimiter(5, 5, fail_open=False, clock=clock)
    open_limiter.set_store_down(True)
    closed_limiter.set_store_down(True)
    assert open_limiter.check("k").allowed is True
    assert closed_limiter.check("k").allowed is False


# ---------------------------------------------------------------- ch 8

def test_snowflake_unique_and_ordered():
    """5,000 IDs from one node: all unique, strictly increasing."""
    clock = FakeMsClock(1_700_000_000_000)
    gen = SnowflakeGenerator(worker_id=3, clock=clock)
    ids = []
    for i in range(5000):
        if i % 100 == 0:
            clock.set(clock.now_ms + 1)
        ids.append(gen.next_id())
    assert len(set(ids)) == 5000
    assert ids == sorted(ids)


def test_snowflake_bit_exact_encoding():
    """Book 8.7: (2000 << 22) | (7 << 12) | 0 == 8,388,636,672."""
    clock = FakeMsClock(2000)
    gen = SnowflakeGenerator(worker_id=7, epoch_ms=0, clock=clock)
    first = gen.next_id()
    assert first == 8_388_636_672
    assert gen.next_id() == 8_388_636_673
    decoded = SnowflakeGenerator.decode(first, epoch_ms=0)
    assert decoded == {"timestamp_ms": 2000, "worker_id": 7, "sequence": 0}


def test_snowflake_clock_regression_pinned_then_fails_closed():
    """Small regression pins the timestamp; > 500 ms fails closed (8.5)."""
    clock = FakeMsClock(2001)
    gen = SnowflakeGenerator(worker_id=7, epoch_ms=0, clock=clock)
    first = gen.next_id()
    clock.set(1999)  # 2 ms backward step
    second = gen.next_id()
    assert second > first  # monotonic: pinned at 2001, sequence 1
    clock.set(1000)  # 1,001 ms backward step: severe drift
    with pytest.raises(ClockRegressionError):
        gen.next_id()


def test_snowflake_sequence_exhaustion_waits_for_next_ms():
    """4096 IDs in one ms, then the generator waits for the next ms (8.4)."""
    calls = {"n": 0}

    def stuck_clock():
        calls["n"] += 1
        return 1000 if calls["n"] <= 4200 else 1001

    gen = SnowflakeGenerator(worker_id=1, epoch_ms=0, clock=stuck_clock)
    ids = [gen.next_id() for _ in range(4097)]
    assert len(set(ids)) == 4097
    assert SnowflakeGenerator.decode(ids[-1], epoch_ms=0)["timestamp_ms"] == 1001


def test_snowflake_horizon_checkpoint_survives_restart(tmp_path):
    """A restarted node never reuses timestamps below its horizon (8.5)."""
    path = tmp_path / "horizon.txt"
    gen1 = SnowflakeGenerator(worker_id=3, clock=lambda: 5000,
                              checkpoint_path=str(path))
    gen1.next_id()
    horizon = gen1.checkpoint_horizon()  # 5000 + 5000
    gen2 = SnowflakeGenerator(worker_id=3, clock=lambda: 2000,
                              checkpoint_path=str(path))
    minted = gen2.next_id()
    assert SnowflakeGenerator.decode(minted)["timestamp_ms"] >= horizon


def test_worker_lease_registry_exclusive_and_quarantined():
    """One owner per worker_id; 60 s quarantine after release (8.5)."""
    clock = FakeClock(0.0)
    registry = WorkerLeaseRegistry(clock=clock)
    assert registry.acquire(7, "host-a")
    assert not registry.acquire(7, "host-b")
    assert registry.renew(7, "host-a")
    assert not registry.renew(7, "host-b")
    assert registry.release(7, "host-a")
    assert not registry.acquire(7, "host-c")  # quarantined
    clock.advance(61)
    assert registry.acquire(7, "host-c")
    with pytest.raises(ValueError):
        registry.acquire(1024, "host-d")


# ---------------------------------------------------------------- ch 9

def test_lru_evicts_least_recently_used():
    """LRU: a scan of cold keys evicts the coldest, not the hot key (9.4)."""
    cache = LRUCache(capacity=3)
    cache.set("a", 1)
    cache.set("b", 2)
    cache.set("c", 3)
    cache.get("a")  # a is hot again
    cache.set("d", 4)
    assert cache.get("a") == 1
    assert cache.get("b") is None  # evicted
    assert cache.get("c") == 3
    assert cache.get("d") == 4


def test_lru_ttl_expiry():
    """Entries expire at their TTL; the next read is a miss."""
    clock = FakeClock(0.0)
    cache = LRUCache(capacity=10, clock=clock)
    cache.set("k", "v", ttl=10)
    assert cache.get("k") == "v"
    clock.advance(11)
    assert cache.get("k") is None


def test_lfu_keeps_hot_key_across_scan():
    """LFU: frequency protects the hot key from a one-hit scan (9.4)."""
    cache = LFUCache(capacity=3)
    cache.set("a", 1)
    cache.get("a")
    cache.get("a")
    cache.set("b", 2)
    cache.set("c", 3)
    cache.set("d", 4)  # must evict b or c, never a
    assert cache.get("a") == 1


def test_cache_stampede_single_flight():
    """10 concurrent misses for one key cause exactly 1 origin load (9.5)."""
    cache = DistributedCache(["s1", "s2", "s3"])
    loads = {"n": 0}

    def loader(key):
        loads["n"] += 1
        import time as _t
        _t.sleep(0.05)
        return "value-for-" + key

    results = []
    threads = [threading.Thread(target=lambda: results.append(
        cache.get_or_fill("hot", loader, ttl=60))) for _ in range(10)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert loads["n"] == 1
    assert results == ["value-for-hot"] * 10


def test_cache_lease_guarded_fill_rejects_stale_writer():
    """A DELETE invalidates the lease; the stale fill is rejected (9.5)."""
    cache = DistributedCache(["s1"])
    _, lease = cache.get_with_lease("product:8821")
    cache.delete("product:8821")  # writer invalidated the key meanwhile
    assert cache.set_if_lease("product:8821", "stale-price-10", lease) is False
    assert cache.get("product:8821") is None
    _, lease2 = cache.get_with_lease("product:8821")
    assert cache.set_if_lease("product:8821", "fresh-price-20", lease2) is True
    assert cache.get("product:8821") == "fresh-price-20"


def test_consistent_hash_moves_only_fraction_on_growth():
    """Adding a 10th node moves ~1/10 of keys, not the whole fleet (9.4)."""
    ring = ConsistentHashRing(["n%d" % i for i in range(9)])
    keys = ["key-%d" % i for i in range(2000)]
    before = {k: ring.get_node(k) for k in keys}
    ring.add_node("n9")
    moved = sum(1 for k in keys if ring.get_node(k) != before[k])
    assert 0 < moved < 400  # ~10% expected, far below (N-1)/N remap


def test_jittered_ttl_spreads_expiry():
    """TTL jitter stays within base .. base * 1.15 (9.5)."""
    import random as _r
    rng = _r.Random(42)
    ttls = [jittered_ttl(100, rng=rng) for _ in range(200)]
    assert all(100 <= t <= 115 for t in ttls)
    assert len(set(ttls)) > 100  # actually spread out


# ---------------------------------------------------------------- ch 10

def test_lock_exclusive_and_reacquire_with_higher_token():
    """At most one holder; the next grant carries a higher token (10.1)."""
    clock = FakeClock(0.0)
    service = LockService(clock=clock)
    first = service.acquire("k", "worker-a", ttl_seconds=30)
    assert first is not None and first.token == 1
    assert service.acquire("k", "worker-b", ttl_seconds=30) is None
    assert service.release("k", "worker-a", token=first.token)
    second = service.acquire("k", "worker-b", ttl_seconds=30)
    assert second is not None and second.token == 2


def test_lock_fencing_rejects_stale_writer():
    """Book 10.7: paused holder's token-1 write is refused after token 2."""
    clock = FakeClock(0.0)
    service = LockService(clock=clock)
    store = FencedStore()
    lease_a = service.acquire("billing", "worker-a", ttl_seconds=10)
    clock.advance(15)  # worker-a pauses past its lease
    service.expire_leases()
    lease_b = service.acquire("billing", "worker-b", ttl_seconds=30)
    assert store.write("ledger", "written by worker-b", lease_b.token) is True
    assert store.write("ledger", "written by worker-a", lease_a.token) is False
    assert store.read("ledger")[0] == "written by worker-b"
    assert store.rejections == 1


def test_lock_conditional_release_and_renew():
    """Wrong-token release/renew fail; the right token succeeds (10.5)."""
    clock = FakeClock(0.0)
    service = LockService(clock=clock)
    lease = service.acquire("k", "worker-a", ttl_seconds=30)
    assert service.release("k", "worker-b", token=lease.token) is False
    assert service.release("k", "worker-a", token=lease.token + 99) is False
    assert service.holder("k") is not None  # still held
    assert service.renew("k", "worker-a", token=lease.token + 99) is None
    renewed = service.renew("k", "worker-a", token=lease.token,
                            extend_seconds=60)
    assert renewed is not None and renewed.expires_at == 60.0
    assert service.release("k", "worker-a", token=lease.token) is True


def test_lock_idempotent_retry_returns_same_lease():
    """Same idempotency key returns the original lease, not a 409 (10.2)."""
    service = LockService()
    first = service.acquire("k", "worker-a", idempotency_key="sess-1")
    again = service.acquire("k", "worker-a", idempotency_key="sess-1")
    assert again is first


# ---------------------------------------------------------------- ch 11

def test_queue_per_key_ordering():
    """All records sharing a key land in one partition, in order (11.1)."""
    queue = MessageQueue(partitions=3)
    for i in range(6):
        queue.produce("orders", "order-7", {"event": i})
    group = queue.subscribe("orders", "billing")
    seen = []
    for p in range(3):
        seen += [(r.offset, r.value) for r in group.poll(p)]
    assert [v["event"] for _, v in sorted(seen)] == list(range(6))
    offsets = [o for o, _ in sorted(seen)]
    assert offsets == list(range(6))


def test_queue_redelivery_after_nack_then_ack():
    """At-least-once: a nacked message is redelivered, then committed."""
    clock = FakeClock(0.0)
    queue = MessageQueue(partitions=1)
    queue.produce("orders", "order-7", {"event": "created"})
    group = queue.subscribe("orders", "billing", visibility_timeout=30,
                            clock=clock)
    first = group.poll(0)
    assert len(first) == 1
    assert group.poll(0) == []  # invisible while in flight
    assert group.nack(0, first[0].offset) is True
    again = group.poll(0)  # redelivered
    assert len(again) == 1 and again[0].offset == first[0].offset
    assert group.ack(0, again[0].offset) is True
    assert group.committed_offset(0) == 1
    assert group.poll(0) == []


def test_queue_visibility_timeout_redelivers_after_crash():
    """A crash before ack replays the message once the timeout lapses."""
    clock = FakeClock(0.0)
    queue = MessageQueue(partitions=1)
    queue.produce("orders", "order-7", {"event": "paid"})
    group = queue.subscribe("orders", "billing", visibility_timeout=10,
                            clock=clock)
    first = group.poll(0)
    assert len(first) == 1
    clock.advance(11)  # consumer crashed; visibility expired
    again = group.poll(0)
    assert len(again) == 1 and again[0].offset == first[0].offset


def test_queue_poison_pill_goes_to_dlq():
    """After max retries the poison pill is quarantined, offset advances."""
    queue = MessageQueue(partitions=1)
    queue.produce("orders", "bad-key", {"event": "poison"})
    queue.produce("orders", "bad-key", {"event": "good"})
    group = queue.subscribe("orders", "billing", max_retries=2)
    record = group.poll(0, max_records=1)[0]
    assert group.nack(0, record.offset) is True
    record = group.poll(0, max_records=1)[0]
    assert group.nack(0, record.offset) == "dead_letter"
    assert len(group.dead_letter) == 1
    assert group.dead_letter[0][1].value == {"event": "poison"}
    assert group.committed_offset(0) == 1
    assert group.poll(0, max_records=1)[0].value == {"event": "good"}


def test_queue_idempotent_producer_no_duplicate():
    """A retried batch with a seen sequence is acked, not appended (11.5)."""
    queue = MessageQueue(partitions=1)
    part, off, dup = queue.produce("orders", "order-7", {"event": 1},
                                   producer_id="p1", sequence=7,
                                   idempotent=True)
    assert dup is False
    part2, off2, dup2 = queue.produce("orders", "order-7", {"event": 1},
                                      producer_id="p1", sequence=7,
                                      idempotent=True)
    assert dup2 is True and part2 == part
    assert len(queue._topics["orders"].partitions[part]) == 1


# ---------------------------------------------------------------- ch 12

def test_scheduler_no_double_run():
    """Two workers claim at once; exactly one gets the job (12.4)."""
    clock = FakeClock(1000.0)
    sched = Scheduler(clock=clock)
    sched.submit("q", {"job": 1})
    lease1 = sched.claim("worker-1", ["q"])
    lease2 = sched.claim("worker-2", ["q"])
    assert lease1 is not None
    assert lease2 is None


def test_scheduler_crash_reclaim_and_fenced_completion():
    """Book 12.7: crashed worker's job returns; the zombie's report is refused."""
    clock = FakeClock(1000.0)
    sched = Scheduler(clock=clock)
    job = sched.submit("q", {"job": 1})
    lease1 = sched.claim("worker-1", ["q"], lease_ttl_seconds=3)
    clock.advance(4)
    assert sched.reclaim_expired() == [job.job_id]
    clock.advance(4)  # past the jittered backoff (2 ** 1 + [0, 1) seconds)
    lease2 = sched.claim("worker-2", ["q"])
    assert lease2 is not None and lease2.attempt_id == 2
    assert sched.complete(job.job_id, lease1.attempt_id, success=True) is False
    assert sched.complete(job.job_id, lease2.attempt_id, success=True) is True
    assert sched.get(job.job_id).state == "SUCCEEDED"


def test_scheduler_dead_letter_after_max_attempts_and_replay():
    """Retryable failures exhaust attempts -> DEAD; replay requeues (12.1)."""
    clock = FakeClock(1000.0)
    sched = Scheduler(clock=clock)
    job = sched.submit("q", {"job": 1}, max_attempts=1)
    lease = sched.claim("worker-1", ["q"])
    assert sched.complete(job.job_id, lease.attempt_id, success=False,
                          retryable=True) is True
    assert sched.get(job.job_id).state == "DEAD"
    assert sched.dead_letter() == [sched.get(job.job_id)]
    assert sched.replay(job.job_id) is True
    assert sched.get(job.job_id).state == "PENDING"


def test_scheduler_recurring_fires_once_per_tick():
    """Deterministic (schedule, epoch) keys: one run per tick, never two."""
    clock = FakeClock(1000.0)
    sched = Scheduler(clock=clock)
    sched.submit_recurring("nightly", "q", {"report": 1}, interval_seconds=10)
    assert sched.claim("w1", ["q"]) is None  # not due until 1010
    clock.advance(10)
    lease1 = sched.claim("w1", ["q"])
    assert lease1 is not None
    assert sched.complete(lease1.job_id, lease1.attempt_id, True) is True
    clock.advance(5)
    assert sched.claim("w1", ["q"]) is None  # next tick is 1020
    clock.advance(5)
    lease2 = sched.claim("w1", ["q"])
    assert lease2 is not None and lease2.job_id != lease1.job_id


def test_scheduler_submit_idempotency():
    """Retrying a submission returns the original job, not a duplicate."""
    sched = Scheduler(clock=FakeClock(1000.0))
    first = sched.submit("q", {"x": 1}, idempotency_key="video-88412")
    second = sched.submit("q", {"x": 1}, idempotency_key="video-88412")
    assert second.job_id == first.job_id
    assert len(sched.list_by_state("PENDING")) == 1


NOON = calendar.timegm((2026, 1, 1, 12, 0, 0, 0, 0, 0))  # 12:00 UTC


# ---------------------------------------------------------------- ch 13

def test_notification_dedupe_suppresses_retry():
    """Same dedup_id within 24 h returns the original id, sends once (13.1)."""
    sent = []

    def provider(channel, payload):
        sent.append(channel)
        return True

    svc = NotificationService(provider=provider, clock=FakeClock(NOON))
    nid1, dup1 = svc.submit("user-42", "order_shipped_v2", ["push", "email"],
                            priority="P1", dedup_id="order-7-shipped")
    nid2, dup2 = svc.submit("user-42", "order_shipped_v2", ["push", "email"],
                            priority="P1", dedup_id="order-7-shipped")
    assert dup1 is False and dup2 is True and nid2 == nid1
    svc.dispatch_all()
    assert sent == ["push", "email"]
    assert svc.get(nid1).state == "SENT"


def test_notification_retry_then_dlq_after_five_attempts():
    """Book 13.7: 5 transient failures -> dead-letter, no infinite loop."""
    clock = FakeClock(NOON)

    def failing_provider(channel, payload):
        raise TransientError("503 overloaded")

    svc = NotificationService(provider=failing_provider, clock=clock)
    nid, _ = svc.submit("user-42", "order_shipped_v2", ["push"],
                        priority="P1", dedup_id="order-10-shipped")
    for _ in range(6):
        svc.dispatch_one()
        clock.advance(61)  # past the largest full-jitter backoff (60 s cap)
    note = svc.get(nid)
    assert note.attempts == 5
    assert note.state == "DEAD"
    assert svc.dead_letter == [nid]


def test_notification_permanent_failure_suppresses_without_retry():
    """Hard bounce: zero retries, destination suppressed at once (13.5)."""
    def provider(channel, payload):
        raise PermanentError("hard bounce")

    svc = NotificationService(provider=provider, clock=FakeClock(NOON))
    nid, _ = svc.submit("user-42", "welcome_v1", ["email"], priority="P1",
                        dedup_id="welcome-1")
    svc.dispatch_one()
    note = svc.get(nid)
    assert note.state == "FAILED"
    assert note.attempts == 0
    assert svc.is_suppressed("email", "user-42")


def test_notification_quiet_hours_defer_non_p0_only():
    """P1 defers during 22:00-08:00 DND; P0 OTP still goes through (13.1)."""
    sent = []

    def provider(channel, payload):
        sent.append(payload["template_id"])
        return True

    night = calendar.timegm((2026, 1, 1, 23, 0, 0, 0, 0, 0))
    svc = NotificationService(provider=provider, clock=FakeClock(night))
    nid_p1, _ = svc.submit("user-42", "digest_v1", ["push"], priority="P1",
                           dedup_id="digest-1")
    nid_p0, _ = svc.submit("user-42", "otp_v1", ["push"], priority="P0",
                           dedup_id="otp-1")
    svc.dispatch_all()
    assert svc.get(nid_p1).state == "DEFERRED"
    assert svc.get(nid_p0).state == "SENT"
    assert sent == ["otp_v1"]


def test_notification_promo_cap_and_opt_in():
    """Promos need opt-in and stop at 3 per user per day (13.1)."""
    sent = []

    def provider(channel, payload):
        sent.append(1)
        return True

    clock = FakeClock(NOON)
    svc = NotificationService(provider=provider, clock=clock)
    nid, _ = svc.submit("user-42", "promo_v1", ["email"], priority="P3",
                        dedup_id="promo-0")
    svc.dispatch_one()
    assert svc.get(nid).state == "FAILED"  # promo_opt_in defaults False
    prefs = Preferences(promo_opt_in=True)
    svc.set_preferences("user-42", prefs)
    for i in range(4):
        nid, _ = svc.submit("user-42", "promo_v1", ["email"], priority="P3",
                            dedup_id="promo-%d" % (i + 1))
        svc.dispatch_one()
    states = [svc.get(n).state for n in
              [svc._dedup["promo-%d" % (i + 1)][0] for i in range(4)]]
    assert states == ["SENT", "SENT", "SENT", "FAILED"]


def test_circuit_breaker_opens_after_five_failures():
    """Book 13.4: 5 consecutive failures -> Open; probe after cooldown."""
    clock = FakeClock(0.0)
    breaker = CircuitBreaker(clock=clock)
    for _ in range(5):
        assert breaker.allow()
        breaker.record_failure()
    assert breaker.state == "open"
    assert breaker.allow() is False
    clock.advance(31)
    assert breaker.allow() is True  # half-open probe
    breaker.record_success()
    assert breaker.state == "closed"


def test_full_jitter_backoff_bounds():
    """sleep in [0, min(60, 2^(attempt-1))]: no synchronized waves (13.5)."""
    import random as _r
    rng = _r.Random(7)
    for attempt, ceiling in ((1, 1.0), (2, 2.0), (3, 4.0), (7, 60.0)):
        delay = notify_backoff(attempt, rng=rng)
        assert 0.0 <= delay <= ceiling


# ---------------------------------------------------------------- demo

def test_demo_runs_end_to_end(capsys):
    """The demo runs all seven modules and prints each step."""
    from dsys.part2_demo import main
    main()
    out = capsys.readouterr().out
    for marker in ("7. Rate limiter", "8. Snowflake", "9. Cache-aside",
                   "10. Lock", "11. Queue", "12. Scheduler",
                   "13. Notification", "Demo complete"):
        assert marker in out
