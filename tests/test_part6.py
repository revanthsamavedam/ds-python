"""Tests for Part VI (chapters 25-28). In-memory state / tmp dirs only."""

import pytest
import random

from dsys.part6_filesync import (
    BlockStore, SyncServer, chunk_bytes, chunk_fixed, chunk_digest,
    merkle_root, sync_file, delta_digests, reassemble,
)
from dsys.part6_collab import (
    Op, apply_op, transform, ot_converges, OTServer, OTReplica,
    CRDTDocument, CRDTReplica, CharOp, crdt_converges,
)
from dsys.part6_exchange import Exchange, OrderBook, BUY, SELL, RiskLimits
from dsys.part6_clicks import ClickAggregator, Click, DAY_SECONDS

CHUNK_KW = dict(min_size=64, max_size=512, mask_bits=6)


def _random_data(n=4096, seed=7):
    """Deterministic non-periodic bytes (periodic data dedups trivially)."""
    return random.Random(seed).randbytes(n)


# ---------------------------------------------------------------------------
# Chapter 25 — File Synchronization
# ---------------------------------------------------------------------------

def test_filesync_prepend_only_dirties_first_chunk():
    """A 1-byte prepend re-uploads ~1 CDC chunk, not the whole file."""
    data = _random_data()
    changed = b"X" + data
    old = chunk_bytes(data, **CHUNK_KW)
    new = chunk_bytes(changed, **CHUNK_KW)
    old_digests = {chunk_digest(c) for c in old}
    dirty = [c for c in new if chunk_digest(c) not in old_digests]
    assert len(dirty) <= 2  # only the first chunk (plus boundary churn)
    assert len(dirty) < len(new) // 2
    fixed_old = {chunk_digest(c) for c in chunk_fixed(data, 512)}
    fixed_dirty = [c for c in chunk_fixed(changed, 512)
                   if chunk_digest(c) not in fixed_old]
    assert len(fixed_dirty) == len(chunk_fixed(changed, 512))


def test_filesync_delta_only_upload():
    """Re-syncing an unchanged file uploads zero chunks."""
    server = SyncServer()
    data = _random_data()
    file_id = server.create_file("/docs/a.txt", [], 0, "laptop", "k1")
    _, up1, total = sync_file(server, file_id, "/docs/a.txt", data, 1,
                              "laptop", "k1", **CHUNK_KW)
    assert up1 == total and total > 1
    _, up2, _ = sync_file(server, file_id, "/docs/a.txt", data, 2,
                          "laptop", "k2", **CHUNK_KW)
    assert up2 == 0
    assert delta_digests(chunk_bytes(data, **CHUNK_KW), server) == []


def test_filesync_small_edit_uploads_only_changed_chunks():
    """Editing the middle of a file uploads only the touched chunk(s)."""
    server = SyncServer()
    data = bytearray(_random_data())
    file_id = server.create_file("/docs/a.txt", [], 0, "laptop", "k1")
    sync_file(server, file_id, "/docs/a.txt", bytes(data), 1,
              "laptop", "k1", **CHUNK_KW)
    data[2000:2010] = b"0123456789"
    _, uploaded, total = sync_file(server, file_id, "/docs/a.txt",
                                   bytes(data), 2, "laptop", "k2", **CHUNK_KW)
    assert 0 < uploaded < total


def test_filesync_conflict_branches_copy():
    """Two offline edits of one base version: first wins, second branches."""
    server = SyncServer()
    data = b"hello world" * 100
    file_id = server.create_file("/docs/n.txt", [], 0, "laptop", "k1")
    r1, _, _ = sync_file(server, file_id, "/docs/n.txt", data, 1,
                         "laptop", "k1", **CHUNK_KW)
    assert r1.status == "committed" and r1.version == 2
    conflict = server.commit(file_id, 1, [], 0, "phone", "k-phone")
    assert conflict.status == "conflict"
    assert conflict.conflict_copy_id is not None
    copy = server.files[conflict.conflict_copy_id]
    assert "conflicted copy" in copy.path
    assert server.files[file_id].version == 2  # mainline untouched


def test_filesync_idempotent_retry_replays_not_conflicts():
    """Retrying a commit with the same idempotency key replays success."""
    server = SyncServer()
    file_id = server.create_file("/docs/n.txt", [], 0, "laptop", "k1")
    r1 = server.commit(file_id, 1, ["abc"], 3, "laptop", "k2")
    assert r1.status == "committed"
    r2 = server.commit(file_id, 1, ["abc"], 3, "laptop", "k2")
    assert r2.status == "replayed" and r2.version == r1.version


def test_filesync_change_feed_and_reassemble():
    """The cursor feed lists every mutation; chunks reassemble the file."""
    server = SyncServer()
    data = _random_data()
    file_id = server.create_file("/docs/a.txt", [], 0, "laptop", "k1")
    sync_file(server, file_id, "/docs/a.txt", data, 1, "laptop", "k1",
              **CHUNK_KW)
    entries = server.changes_since(0)
    assert [e[0] for e in entries] == sorted(e[0] for e in entries)
    assert entries[-1][2] == "UPSERT"
    assert reassemble(server, server.files[file_id].chunks) == data
    assert merkle_root(server.files[file_id].chunks) != merkle_root([])


def test_filesync_block_store_dedup():
    """Identical chunks stored once; missing() finds only new digests."""
    store = BlockStore()
    d1, new1 = store.put(b"abc")
    d2, new2 = store.put(b"abc")
    assert d1 == d2 and new1 is True and new2 is False
    assert store.missing([d1, "0" * 64]) == ["0" * 64]
    assert len(store) == 1


# ---------------------------------------------------------------------------
# Chapter 26 — Collaborative Editing
# ---------------------------------------------------------------------------

def test_collab_raw_positions_diverge():
    """The book's 'cat' trace: raw positional edits give chast vs chats."""
    ada = apply_op("cat", Op("ins", 1, text="h", site_id=1))
    bob = apply_op("cat", Op("ins", 3, text="s", site_id=2))
    assert apply_op(ada, Op("ins", 3, text="s", site_id=2)) == "chast"
    assert apply_op(bob, Op("ins", 1, text="h", site_id=1)) == "chats"


def test_collab_ot_converges_both_orders():
    """OT transform makes both delivery orders land on 'chats'."""
    a_first, b_first = ot_converges(
        "cat", Op("ins", 1, text="h", site_id=1),
        Op("ins", 3, text="s", site_id=2))
    assert a_first == b_first == "chats"


def test_collab_ot_same_position_tiebreak():
    """Concurrent inserts at the same spot converge deterministically."""
    a_first, b_first = ot_converges(
        "cat", Op("ins", 2, text="r", site_id=1),
        Op("ins", 2, text="n", site_id=2))
    assert a_first == b_first
    assert sorted(a_first) == sorted("carnt") and len(a_first) == 5


def test_collab_ot_insert_delete_transform():
    """An insert is shifted past a concurrent delete of earlier text."""
    ins = Op("ins", 5, text="X", site_id=1)
    dele = Op("del", 0, length=2, site_id=2)
    assert transform(ins, dele).pos == 3
    assert apply_op(apply_op("abcdef", dele), transform(ins, dele)) \
        == "cdeXf"


def test_collab_server_two_editors_converge():
    """Two replicas editing through the server end with identical text."""
    server = OTServer("cat")
    ada = OTReplica(server, site_id=1, initial="cat")
    bob = OTReplica(server, site_id=2, initial="cat")
    ada.local_insert(1, "h")
    bob.local_insert(3, "s")
    bob.receive_remote(server.log[0])
    ada.receive_remote(server.log[1])
    assert ada.text == bob.text == server.text == "chats"


def test_collab_crdt_converges_all_orderings():
    """CRDT inserts applied in every order reach the same text."""
    ops = [CharOp("ins", char_id=(1, 1), left_id=None, char="c"),
           CharOp("ins", char_id=(2, 1), left_id=(1, 1), char="a"),
           CharOp("ins", char_id=(3, 1), left_id=(2, 1), char="t"),
           CharOp("ins", char_id=(4, 2), left_id=(2, 1), char="r"),
           CharOp("ins", char_id=(4, 1), left_id=(2, 1), char="n")]
    assert crdt_converges(ops) is True
    doc = CRDTDocument()
    for op in ops:
        doc.apply(op)
    assert doc.text() == "carnt"


def test_collab_crdt_delete_is_tombstone_and_idempotent():
    """Deletes hide text but keep anchors; duplicate delivery is a no-op."""
    replica = CRDTReplica(site_id=1)
    op_c = replica.insert(None, "c")
    op_a = replica.insert(op_c.char_id, "a")
    assert replica.text() == "ca"
    replica.receive(CharOp("del", target=op_a.char_id))
    replica.receive(CharOp("del", target=op_a.char_id))  # duplicate
    assert replica.text() == "c"
    assert replica.doc.apply(op_c) is False  # already applied


# ---------------------------------------------------------------------------
# Chapter 27 — Stock Exchange Matching Engine
# ---------------------------------------------------------------------------

def _seven_order_book():
    """Replay the book's §27.7 seven-order simulation."""
    ex = Exchange("ACME")
    ex.set_reference_price(1005)
    for i, (side, price, qty) in enumerate([
            (SELL, 1010, 50), (SELL, 1005, 30), (SELL, 1005, 40),
            (BUY, 1000, 60), (BUY, 1005, 50), (BUY, 1010, 100),
            (SELL, 995, 80)], start=1):
        ex.submit_order(f"firm_{i}", side, price, qty, cl_ord_id=f"o{i}")
    return ex


def test_exchange_book_simulation_matches_book():
    """§27.7: 200 shares trade, 10 remain bid at 1000, asks empty."""
    ex = _seven_order_book()
    assert ex.total_traded() == 200
    assert ex.book.best_bid == 1000
    assert ex.book.best_ask is None
    assert ex.book.depth(BUY) == {1000: 10}


def test_exchange_price_time_priority_fifo():
    """At one price, the earlier order fills first (FIFO)."""
    ex = Exchange("ACME")
    ex.submit_order("f1", SELL, 1005, 30, cl_ord_id="a")
    ex.submit_order("f2", SELL, 1005, 40, cl_ord_id="b")
    out = ex.submit_order("f3", BUY, 1005, 50, cl_ord_id="c")
    assert [t.qty for t in out["trades"]] == [30, 20]
    assert [t.buy_order_id for t in out["trades"]] == [3, 3]
    assert ex.book.depth(SELL) == {1005: 20}


def test_exchange_trades_at_resting_price():
    """An aggressive order gets price improvement at the resting price."""
    ex = Exchange("ACME")
    ex.submit_order("f1", SELL, 1005, 10, cl_ord_id="a")
    out = ex.submit_order("f2", BUY, 1010, 10, cl_ord_id="b")
    assert len(out["trades"]) == 1
    assert out["trades"][0].price_ticks == 1005  # resting price, not 1010


def test_exchange_ioc_does_not_rest():
    """An IOC order's unfilled remainder never rests in the book."""
    ex = Exchange("ACME")
    ex.submit_order("f1", SELL, 1005, 10, cl_ord_id="a")
    out = ex.submit_order("f2", BUY, 1005, 40, cl_ord_id="b", tif="IOC")
    assert out["trades"][0].qty == 10
    assert ex.book.best_bid is None and ex.book.best_ask is None


def test_exchange_cancel_and_reduce():
    """Cancels remove orders; reducing quantity keeps time priority."""
    ex = Exchange("ACME")
    ex.submit_order("f1", BUY, 1000, 60, cl_ord_id="a")
    ex.submit_order("f2", BUY, 1000, 40, cl_ord_id="b")
    assert ex.book.reduce(1, 10) is True
    assert ex.book.depth(BUY) == {1000: 50}
    assert ex.cancel_order(2) is True
    assert ex.book.depth(BUY) == {1000: 10}
    assert ex.cancel_order(999) is False


def test_exchange_risk_rejects_oversize_and_notional():
    """Pre-trade risk rejects orders over the size and notional caps."""
    ex = Exchange("ACME")
    ex.set_limits("risky", RiskLimits(max_order_qty=100,
                                      max_notional_ticks=50000))
    big = ex.submit_order("risky", BUY, 1000, 101, cl_ord_id="big")
    assert big["status"] == "rejected" and big["reason"] == "ORDER_TOO_LARGE"
    rich = ex.submit_order("risky", BUY, 1000, 60, cl_ord_id="rich")
    assert rich["status"] == "rejected"
    assert rich["reason"] == "NOTIONAL_EXCEEDED"
    assert ex.book.best_bid is None  # rejected orders never touch the book


def test_exchange_risk_collar_and_kill_switch():
    """Fat-finger collar and firm kill switch reject before matching."""
    ex = Exchange("ACME")
    ex.set_reference_price(1000)
    far = ex.submit_order("f1", BUY, 2000, 10, cl_ord_id="far")
    assert far["status"] == "rejected" and far["reason"] == "PRICE_COLLAR"
    ex.halt_firm("f1")
    halted = ex.submit_order("f1", BUY, 1000, 10, cl_ord_id="halt")
    assert halted["status"] == "rejected"
    assert halted["reason"] == "KILL_SWITCH"


def test_exchange_self_trade_prevention():
    """A firm never trades with itself; its resting order is cancelled."""
    ex = Exchange("ACME")
    ex.submit_order("f1", SELL, 1005, 10, cl_ord_id="a")
    out = ex.submit_order("f1", BUY, 1005, 10, cl_ord_id="b")
    assert out["trades"] == []
    assert out["cancelled_self"] == [1]
    assert ex.book.best_ask is None


def test_exchange_idempotent_resubmit_replays():
    """Resubmitting a cl_ord_id replays the first outcome, no double fill."""
    ex = Exchange("ACME")
    first = ex.submit_order("f1", BUY, 1000, 10, cl_ord_id="dup")
    second = ex.submit_order("f1", BUY, 1000, 10, cl_ord_id="dup")
    assert second["status"] == "replayed"
    assert len(ex.book.orders) == 1
    assert ex.book.depth(BUY) == {1000: 10}


# ---------------------------------------------------------------------------
# Chapter 28 — Click Aggregation
# ---------------------------------------------------------------------------

def _feed(agg, events):
    """Feed (click_id, ad_id, event_ts, ingest_ts) tuples into ``agg``."""
    return [agg.ingest(Click(cid, ad, ev, ing))
            for cid, ad, ev, ing in events]


def test_clicks_event_time_windowing():
    """Clicks land in the window of their event time, not arrival time."""
    agg = ClickAggregator(window_seconds=10, watermark_lag=5,
                          allowed_lateness=20)
    _feed(agg, [("c1", 7, 1, 1), ("c2", 7, 3, 3), ("c3", 7, 12, 12),
                ("c4", 7, 15, 15)])
    counts = {(w.ad_id, w.window_start): w.count for w in agg.windows()}
    assert counts == {(7, 0): 2, (7, 10): 2}
    # Arrival-time bucketing would agree here; the delayed click proves it:
    _feed(agg, [("c5", 7, 7, 65)])  # happened at 7s, arrived at 65s
    counts = {(w.ad_id, w.window_start): w.count for w in agg.windows()}
    assert counts[(7, 0)] == 3
    assert (7, 60) not in counts


def test_clicks_watermark_closes_windows():
    """A window turns PROVISIONAL once the watermark passes its end."""
    agg = ClickAggregator(window_seconds=10, watermark_lag=5,
                          allowed_lateness=20)
    _feed(agg, [("c1", 7, 1, 1), ("c2", 7, 9, 9)])
    assert agg.windows()[0].status == "OPEN"
    _feed(agg, [("c3", 7, 16, 16)])  # watermark now 16 - 5 = 11 >= 10
    assert agg.watermark == 11
    assert agg.windows(ad_id=7)[0].status == "PROVISIONAL"


def test_clicks_dedupe_by_click_id():
    """A retried beacon with the same click id counts at most once."""
    agg = ClickAggregator(window_seconds=10, watermark_lag=5,
                          allowed_lateness=20)
    results = _feed(agg, [("c1", 7, 1, 1), ("c1", 7, 1, 2),
                          ("c1", 7, 1, 3)])
    assert results == ["accepted", "duplicate", "duplicate"]
    assert agg.duplicates == 2
    assert agg.windows()[0].count == 1


def test_clicks_late_within_grace_updates_revision():
    """A late click inside allowed lateness updates the window count."""
    agg = ClickAggregator(window_seconds=10, watermark_lag=5,
                          allowed_lateness=20)
    _feed(agg, [("c1", 7, 1, 1), ("c2", 7, 9, 9), ("c3", 7, 16, 16)])
    before = agg.windows(ad_id=7)[0]
    assert before.status == "PROVISIONAL"
    result = agg.ingest(Click("c4", 7, 7, 17))  # late, but within grace
    assert result == "accepted"
    after = agg.windows(ad_id=7)[0]
    assert after.count == before.count + 1
    assert after.revision == before.revision + 1


def test_clicks_extreme_straggler_goes_to_side_output():
    """A click past window end + lateness routes to the side output."""
    agg = ClickAggregator(window_seconds=10, watermark_lag=5,
                          allowed_lateness=20)
    _feed(agg, [("c1", 7, 1, 1), ("c2", 7, 9, 9),
                ("c3", 7, 40, 40)])  # watermark 35 > 10 + 20
    assert agg.ingest(Click("c9", 7, 2, 41)) == "late"
    assert len(agg.late_events) == 1
    assert agg.windows(ad_id=7)[0].count == 2  # straggler not counted live


def test_clicks_finalize_reconciles_exact_counts():
    """Nightly reconciliation folds stragglers in and marks windows FINAL."""
    agg = ClickAggregator(window_seconds=10, watermark_lag=5,
                          allowed_lateness=20)
    _feed(agg, [("c1", 7, 1, 1), ("c2", 7, 9, 9),
                ("c3", 7, 40, 40), ("c9", 7, 2, 41)])
    agg.finalize()
    windows = {(w.window_start): (w.count, w.status)
               for w in agg.windows(ad_id=7)}
    assert windows[0] == (3, "FINAL")  # straggler c9 restored
    assert windows[40] == (1, "FINAL")


def test_clicks_top_k_and_future_clamp():
    """Top-K ranks ads per window; future timestamps are clamped."""
    agg = ClickAggregator(window_seconds=10, watermark_lag=5,
                          allowed_lateness=20)
    _feed(agg, [("a1", 7, 1, 1), ("a2", 7, 2, 2), ("b1", 9, 3, 3)])
    assert agg.top_k(0, k=2) == [(7, 2), (9, 1)]
    result = agg.ingest(Click("f1", 7, 10_000, 5))  # clock from 2031
    assert result == "accepted"
    assert agg.archive[-1].event_ts == 5  # clamped to ingest time
    old = agg.ingest(Click("o1", 7, 1, 8 * DAY_SECONDS + 100))
    assert old == "dead_letter"
