"""End-to-end demo for Part II (chapters 7-13).

Run:  python3 -m dsys.part2_demo
"""

from .part2_rate_limiter import GCRALimiter
from .part2_id_generator import SnowflakeGenerator
from .part2_cache import DistributedCache
from .part2_lock import LockService, FencedStore
from .part2_queue import MessageQueue
from .part2_scheduler import Scheduler
from .part2_notification import NotificationService


def main():
    """Run a short end-to-end demo across all seven Part II modules."""
    print("=== Part II demo: chapters 7-13 ===\n")

    # 7. Rate limiter: 5 req/s, burst 5 — a 7-request burst sheds 2.
    limiter = GCRALimiter(rate_per_second=5, burst=5)
    verdicts = [limiter.allow("tenant-42").allowed for _ in range(7)]
    print("7. Rate limiter (5 req/s, burst 5): 7-request burst ->",
          verdicts, " (first 5 allowed, last 2 shed with 429)")

    # 8. Unique IDs: three Snowflake IDs, strictly increasing.
    ids = SnowflakeGenerator(worker_id=7)
    minted = [ids.next_id() for _ in range(3)]
    print("8. Snowflake IDs (worker 7):", minted,
          "->", [SnowflakeGenerator.decode(i) for i in minted])

    # 9. Distributed cache: cache-aside fill, then a hit.
    cache = DistributedCache(["shard-a", "shard-b", "shard-c"])
    loads = {"calls": 0}

    def load_from_db(key):
        """Simulate one origin database read for ``key``."""
        loads["calls"] += 1
        return {"product": key, "price_cents": 4900}

    first = cache.get_or_fill("product:8821", load_from_db, ttl=300)
    second = cache.get_or_fill("product:8821", load_from_db, ttl=300)
    print("9. Cache-aside: first read", first, "| second read", second,
          "| DB loads:", loads["calls"], "(single-flight: 1 load, 1 hit)")

    # 10. Lock + fenced write: stale holder's write is rejected.
    locks = LockService()
    store = FencedStore()
    lease_a = locks.acquire("nightly-billing", "worker-a", ttl_seconds=0.05)
    import time as _time
    _time.sleep(0.06)
    locks.expire_leases()
    lease_b = locks.acquire("nightly-billing", "worker-b", ttl_seconds=30)
    ok_new = store.write("ledger", "written by worker-b", lease_b.token)
    ok_stale = store.write("ledger", "written by worker-a", lease_a.token)
    print("10. Lock: worker-a token", lease_a.token, "expired; worker-b token",
          lease_b.token, "| fenced writes: new", ok_new, ", stale", ok_stale)

    # 11. Queue: produce order events, deliver, ack.
    queue = MessageQueue(partitions=3)
    for event in ("created", "paid", "shipped"):
        queue.produce("orders", "order-7", {"event": event})
    group = queue.subscribe("orders", "billing-service")
    batch = []
    for p in range(3):
        for record in group.poll(p):
            group.ack(p, record.offset)
            batch.append(record)
    print("11. Queue: delivered", [(r.key, r.value) for r in batch],
          "| committed offsets:", [group.committed_offset(p) for p in range(3)])

    # 12. Scheduler: claim a job, complete it, no double-run.
    sched = Scheduler()
    sched.submit("media-transcode", {"asset_id": "vid_992"}, priority=1)
    lease1 = sched.claim("worker-1", ["media-transcode"])
    lease2 = sched.claim("worker-2", ["media-transcode"])
    done = sched.complete(lease1.job_id, lease1.attempt_id, success=True)
    print("12. Scheduler: worker-1 claimed", lease1.job_id,
          "(attempt", lease1.attempt_id, "); worker-2 got", lease2,
          "| completion accepted:", done)

    # 13. Notification: dedupe + fan-out to push and email.
    sent = []

    def fake_provider(channel, payload):
        """Record one provider send instead of calling a real gateway."""
        sent.append((channel, payload["template_id"]))
        return True

    notify = NotificationService(provider=fake_provider)
    from .part2_notification import Preferences as _Prefs
    _prefs = _Prefs(quiet_enabled=False)
    notify.set_preferences("user-42", _prefs)
    nid, dup1 = notify.submit("user-42", "order_shipped_v2",
                              ["push", "email"], priority="P1",
                              dedup_id="order-7-shipped")
    nid2, dup2 = notify.submit("user-42", "order_shipped_v2",
                               ["push", "email"], priority="P1",
                               dedup_id="order-7-shipped")
    notify.dispatch_all()
    print("13. Notification: first submit", nid, "duplicate?", dup1,
          "| retry submit", nid2, "duplicate?", dup2,
          "| sends:", sent)
    print("\nDemo complete: all seven Part II systems ran end to end.")


if __name__ == "__main__":
    main()
