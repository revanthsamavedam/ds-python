"""Part VI demo — run with ``python3 -m dsys.part6_demo``.

Walks through all four Part VI chapters end to end: sync a changed
file (delta upload only), converge two editors, match orders in the
exchange, and aggregate clicks with a watermark.
"""

from .part6_filesync import SyncServer, sync_file, chunk_bytes, chunk_fixed
from .part6_collab import OTServer, OTReplica, ot_converges, Op, crdt_converges, CharOp
from .part6_exchange import Exchange, BUY, SELL
from .part6_clicks import ClickAggregator, Click


def demo_filesync():
    """Sync one changed file: only the changed chunk crosses the wire."""
    print("== Chapter 25: File Synchronization ==")
    server = SyncServer()
    import random
    data = random.Random(7).randbytes(4096)  # 4096-byte file
    file_id = server.create_file("/docs/notes.txt", [], 0, "laptop", "op-1")
    result, uploaded, total = sync_file(
        server, file_id, "/docs/notes.txt", data, 1, "laptop", "op-1",
        min_size=64, max_size=512, mask_bits=6)
    print(f"  first sync: uploaded {uploaded}/{total} chunks, "
          f"now version {result.version}")
    # One byte prepended at the start of the file.
    changed = b"X" + data
    result, uploaded, total = sync_file(
        server, file_id, "/docs/notes.txt", changed, result.version,
        "laptop", "op-2", min_size=64, max_size=512, mask_bits=6)
    fixed_dirty = len(chunk_fixed(changed, 512))
    print(f"  after 1-byte prepend: uploaded {uploaded}/{total} chunks "
          f"(fixed-size slicing would resend {fixed_dirty})")
    # A second device edits the same base version while offline.
    stale = server.commit(file_id, 1, [], 0, "phone", "op-phone")
    print(f"  phone commits against stale version 1: {stale.status}"
          f" (conflict copy id {stale.conflict_copy_id})")
    print(f"  change feed: {server.changes_since(0)}")


def demo_collab():
    """Two authors type into 'cat' at the same time; both see 'chats'."""
    print("== Chapter 26: Collaborative Editing ==")
    server = OTServer("cat")
    ada = OTReplica(server, site_id=1, initial="cat")
    bob = OTReplica(server, site_id=2, initial="cat")
    ada_op = Op("ins", 1, text="h", site_id=1, clock=1)
    bob_op = Op("ins", 3, text="s", site_id=2, clock=1)
    a_first, b_first = ot_converges("cat", ada_op, bob_op)
    print(f"  raw positional edits would diverge; OT converges: "
          f"'{a_first}' == '{b_first}'")
    server2 = OTServer("cat")
    ada2 = OTReplica(server2, site_id=1, initial="cat")
    bob2 = OTReplica(server2, site_id=2, initial="cat")
    ada2.local_insert(1, "h")
    bob2.local_insert(3, "s")
    bob2.receive_remote(server2.log[0])
    ada2.receive_remote(server2.log[1])
    print(f"  via the server: ada sees '{ada2.text}', "
          f"bob sees '{bob2.text}'")
    # Same-position inserts, CRDT order: every ordering converges.
    ops = [CharOp("ins", char_id=(1, 1), left_id=None, char="c"),
           CharOp("ins", char_id=(2, 1), left_id=(1, 1), char="a"),
           CharOp("ins", char_id=(3, 1), left_id=(2, 1), char="t"),
           CharOp("ins", char_id=(4, 2), left_id=(2, 1), char="r"),
           CharOp("ins", char_id=(4, 1), left_id=(2, 1), char="n")]
    print(f"  CRDT: all delivery orders converge: {crdt_converges(ops)}")


def demo_exchange():
    """Run the book's seven-order simulation (§27.7) through the engine."""
    print("== Chapter 27: Stock Exchange Matching Engine ==")
    ex = Exchange("ACME")
    ex.set_reference_price(1005)
    orders = [(SELL, 1010, 50), (SELL, 1005, 30), (SELL, 1005, 40),
              (BUY, 1000, 60), (BUY, 1005, 50), (BUY, 1010, 100),
              (SELL, 995, 80)]
    for i, (side, price, qty) in enumerate(orders, start=1):
        out = ex.submit_order(f"firm_{i}", side, price, qty,
                              cl_ord_id=f"ord-{i}")
        for t in out["trades"]:
            print(f"  trade: {t.qty} @ {t.price_ticks} "
                  f"(buy order {t.buy_order_id}, sell order {t.sell_order_id})")
    print(f"  shares traded: {ex.total_traded()}, "
          f"best bid: {ex.book.best_bid}, best ask: {ex.book.best_ask}")
    risky = ex.submit_order("firm_1", BUY, 1005, 200000,
                            cl_ord_id="too-big")
    print(f"  oversized order: {risky['status']} ({risky['reason']})")


def demo_clicks():
    """Aggregate out-of-order, duplicated, late clicks by event time."""
    print("== Chapter 28: Ad Click Aggregation ==")
    agg = ClickAggregator(window_seconds=10, watermark_lag=5,
                          allowed_lateness=20)
    stream = [
        Click("c1", 7, 1, 1), Click("c2", 7, 3, 3), Click("c3", 7, 4, 4),
        Click("c4", 7, 6, 6), Click("c5", 7, 8, 8), Click("c6", 7, 9, 9),
        Click("c1", 7, 1, 10),          # duplicate retry
        Click("c7", 7, 7, 12),          # arrives late, still in window
        Click("c8", 7, 12, 12), Click("c9", 7, 15, 15),
        Click("c10", 7, 18, 18), Click("c11", 7, 22, 22),
        Click("c12", 7, 25, 25),
        Click("c14", 7, 36, 36),         # pushes the watermark past 30 s
        Click("c13", 7, 2, 70),         # extreme straggler
    ]
    for click in stream:
        print(f"  click {click.click_id} @ event {click.event_ts}s "
              f"(ingest {click.ingest_ts}s): {agg.ingest(click)}")
    for w in agg.windows(ad_id=7):
        print(f"  window {w.window_start:.0f}-{(w.window_start + 10):.0f}s: "
              f"{w.count} clicks, {w.status} (rev {w.revision})")
    print(f"  duplicates dropped: {agg.duplicates}, "
          f"late side output: {len(agg.late_events)}")
    agg.finalize()
    for w in agg.windows(ad_id=7):
        print(f"  after nightly reconciliation: window "
              f"{w.window_start:.0f}s: {w.count} clicks, {w.status}")


def main():
    """Run the Part VI end-to-end demo across all four modules."""
    demo_filesync()
    demo_collab()
    demo_exchange()
    demo_clicks()
    print("Part VI demo complete.")


if __name__ == "__main__":
    main()
