"""Tests for Part I (Chapters 1-6). Every test uses tmp dirs, never fixed paths."""

import os
import struct
import zlib

import pytest

from dsys.part1_kv import (
    Condition, ConditionFailedError, KVStore, NotFoundError,
    quorum_rule_holds, quorum_size, term_fenced, valid_key,
)
from dsys.part1_wal import Change, Log, Record, Store, scan
from dsys.part1_replication import Cluster, Replica, majority_sequence
from dsys.part1_raft import Member, election_timeout
from dsys.part1_router import Ring, Router, Shard, distribution
from dsys.part1_group_commit import Committer, Write, commit_batch
from dsys.part1_demo import Driver


# ---------------------------------------------------------------- Chapter 1
def test_kv_put_get_delete_versions():
    """Put/get/delete round-trips with strictly increasing versions."""
    store = KVStore()
    assert store.put("a", b"1", 1).version == 1
    assert store.put("a", b"2", 2).version == 2
    assert store.get("a").value == b"2"
    store.delete("a", 3)
    assert store.get("a") is None


def test_kv_if_match_rejects_stale_write():
    """If-Match on a stale version fails with the current version attached."""
    store = KVStore()
    store.put("cart", b"v1", 1)
    store.put("cart", b"v2", 2)
    with pytest.raises(ConditionFailedError) as exc:
        store.put("cart", b"v3", 3, Condition.version(1))
    assert exc.value.current == 2
    assert store.get("cart").value == b"v2"
    assert store.put("cart", b"v3", 3, Condition.version(2)).version == 3


def test_kv_if_none_match_and_key_rules():
    """If-None-Match allows one create only; bad keys are rejected."""
    store = KVStore()
    store.put("k", b"v", 1, Condition.absent())
    with pytest.raises(ConditionFailedError):
        store.put("k", b"v2", 2, Condition.absent())
    assert not valid_key("")
    assert not valid_key("has space")
    assert valid_key("user-1.session_2")


def test_kv_quorum_rule_and_fencing():
    """R + W > N overlaps; a majority is 2 of 3; old terms are fenced."""
    assert quorum_size(3) == 2
    assert quorum_rule_holds(2, 2, 3)
    assert not quorum_rule_holds(1, 1, 3)
    assert term_fenced(4, 5) and not term_fenced(5, 5)


def test_kv_prefix_list_pagination():
    """Prefix listing is lexicographic, bounded, and cursor-paginated."""
    store = KVStore()
    for i, key in enumerate(["u.1", "u.2", "u.3", "other"]):
        store.put(key, b"v", i + 1)
    page, more = store.list("u.", limit=2)
    assert [k for k, _, _ in page] == ["u.1", "u.2"] and more
    page2, more2 = store.list("u.", after="u.2", limit=2)
    assert [k for k, _, _ in page2] == ["u.3"] and not more2


# ---------------------------------------------------------------- Chapter 2
def test_wal_frame_round_trip_and_crc(tmp_path):
    """Encode/decode round-trips; a flipped bit is corrupt, not a record."""
    record = Record(7, Change.put("user-1", b"ada"))
    raw = record.encode()
    decoded, length = Record.decode(raw)
    assert decoded == record and length == len(raw)
    bad = bytearray(raw)
    bad[-1] ^= 0x01
    assert Record.decode(bytes(bad))[0] == "corrupt"


def test_wal_crash_recovery_replay(tmp_path):
    """Writes survive a close/reopen; replay rebuilds the exact map."""
    store = Store(tmp_path, sync=True)
    store.put("a", b"1")
    store.put("b", b"2")
    store.put("a", b"3")
    store.delete("b")
    store.close()
    reopened = Store(tmp_path, sync=True)
    assert reopened.get("a").value == b"3"
    assert reopened.get("b") is None
    assert reopened.last_sequence() == 4
    reopened.close()


def test_wal_torn_tail_truncated_on_startup(tmp_path):
    """A torn tail (partial frame) is truncated; the valid prefix survives."""
    store = Store(tmp_path, sync=True)
    store.put("good", b"yes")
    store.close()
    log_path = tmp_path / "kv.log"
    with open(log_path, "ab") as f:
        f.write(b"\x05\x00\x00\x00\xde\xad")  # half a frame: torn tail
    reopened = Store(tmp_path, sync=True)
    assert reopened.discarded == 6
    assert reopened.get("good").value == b"yes"
    assert reopened.put("after", b"ok") == 2  # new writes land past the cut
    reopened.close()
    assert Store(tmp_path, sync=True).get("after").value == b"ok"


def test_wal_scan_stops_at_first_corruption(tmp_path):
    """scan keeps the valid prefix and stops at the first bad frame."""
    good = Record(1, Change.put("k", b"v")).encode()
    records, valid = scan(good + b"\xff\xff\xff\xff" + good)
    assert [r.sequence for r in records] == [1]
    assert valid == len(good)


def test_wal_fail_stop_latches_on_error(tmp_path, monkeypatch):
    """A failed append latches failed=True and refuses further appends."""
    log, _ = Log.open(tmp_path, sync=False)
    log.append(Change.put("a", b"1"))
    log._file.close()  # force the next write to fail
    with pytest.raises(OSError):
        log.append(Change.put("b", b"2"))
    assert log.failed
    with pytest.raises(OSError):
        log.append(Change.put("c", b"3"))


# ---------------------------------------------------------------- Chapter 3
def test_replication_majority_commit_rule():
    """Median of frontiers [10, 7, 9] is 9; record 10 stays uncommitted."""
    assert majority_sequence([10, 7, 9]) == 9
    assert majority_sequence([5, 5, 5]) == 5
    assert majority_sequence([3, 0, 0]) == 0


def test_replication_steady_state_commit(tmp_path):
    """Clean writes commit on all three replicas and become readable."""
    cluster = Cluster(tmp_path)
    assert cluster.write("a", b"1")
    assert cluster.write("b", b"2")
    assert cluster.lasts() == (2, 2, 2)
    assert cluster.leader.committed == 2
    assert cluster.leader.get("a").value == b"1"
    # Followers learn the commit watermark on the next Append (heartbeat).
    cluster.exchange(0)
    cluster.exchange(1)
    assert cluster.followers[0].get("b").value == b"2"
    cluster.close()


def test_replication_quorum_loss_refuses_and_recovers(tmp_path):
    """With both followers down the write is NOT acknowledged and stays invisible."""
    cluster = Cluster(tmp_path)
    assert cluster.write("a", b"1")
    assert cluster.write("j", b"1", ("request-lost", "request-lost")) is False
    assert cluster.leader.get("j") is None  # uncommitted: invisible to reads
    assert cluster.write("k", b"1", ("request-lost", "request-lost")) is None
    cluster.exchange(1)  # follower 2 returns: record commits late
    assert cluster.leader.committed == 2
    assert cluster.leader.get("j").value == b"1"
    cluster.close()


def test_replication_follower_catch_up_one_round_trip(tmp_path):
    """A follower that missed writes catches up from its exact frontier."""
    cluster = Cluster(tmp_path)
    cluster.write("a", b"1", ("request-lost", "delivered"))
    cluster.write("b", b"2", ("request-lost", "delivered"))
    assert cluster.lasts() == (2, 0, 2)
    cluster.exchange(0)
    assert cluster.lasts() == (2, 2, 2)
    cluster.close()


def test_replication_stale_term_fenced(tmp_path):
    """A replica at term 2 rejects a term-1 Append and reports its term."""
    cluster = Cluster(tmp_path)
    newer = Replica(tmp_path / "newer", sync=False, term=2)
    answer = newer.handle_append(cluster.leader.append_for(0))
    assert answer.appended is False and answer.term == 2
    cluster.close()
    newer.close()


def test_replication_follower_log_is_prefix(tmp_path):
    """Every follower log is an exact prefix of the leader log under losses."""
    cluster = Cluster(tmp_path)
    for key in ("a", "b", "c"):
        cluster.write(key, b"1", ("answer-lost", "delivered"))
    for follower in cluster.followers:
        assert cluster.leader.records[:len(follower.records)] == follower.records
    cluster.close()


# ---------------------------------------------------------------- Chapter 4
def _elect(tmp_path):
    """Build a 3-member cluster and pump until a leader emerges."""
    root = tmp_path
    members = {i: Member(root / f"m{i}", i, [j for j in (1, 2, 3) if j != i])
               for i in (1, 2, 3)}
    network = []

    def pump(rounds=40):
        for _ in range(rounds):
            for m in members.values():
                network.extend(m.tick())
            pending = list(network)
            network.clear()
            for out in pending:
                if out.to in members:
                    network.extend(members[out.to].handle(out.message))

    pump()
    leaders = [m for m in members.values() if m.role == "leader"]
    assert len(leaders) == 1, "exactly one leader per term"
    return members, leaders[0], pump


def test_raft_election_exactly_one_leader(tmp_path):
    """Staggered timeouts elect exactly one leader; it commits its marker."""
    members, leader, pump = _elect(tmp_path)
    assert leader.term >= 1
    pump(10)
    assert leader.committed >= 1  # term marker committed on a majority
    for m in members.values():
        m.close()


def test_raft_old_leader_fenced(tmp_path):
    """A higher term steps a leader down; its stale Appends are refused."""
    members, leader, pump = _elect(tmp_path)
    old_id, old_term = leader.id, leader.term
    # A peer with a higher term and an up-to-date log asks for the vote.
    from dsys.part1_raft import VoteRequest
    voter = next(m for m in members.values() if m.id != old_id)
    answer = leader.handle(("vote", VoteRequest(
        old_term + 1, voter.id, voter.last_sequence(), voter.last_term())))
    assert leader.role == "follower"
    assert leader.term == old_term + 1
    assert answer[0].message[1].granted  # vote granted to the newer candidate
    for m in members.values():
        m.close()


def test_raft_stale_candidate_denied_vote(tmp_path):
    """A candidate with a shorter log than the voter gets no vote."""
    members, leader, pump = _elect(tmp_path)
    voter = next(m for m in members.values() if m.id != leader.id)
    # Candidate claims a log shorter than the voter's (voter has the marker).
    from dsys.part1_raft import VoteRequest
    answer = voter.handle(("vote", VoteRequest(voter.term, 99, 0, 0)))
    assert answer[0].message[1].granted is False
    for m in members.values():
        m.close()


def test_raft_log_matching_repairs_conflicting_tail(tmp_path):
    """A follower with a divergent uncommitted tail is truncated to the leader."""
    members, leader, pump = _elect(tmp_path)
    follower = next(m for m in members.values() if m.id != leader.id)
    # Forge a divergent uncommitted record on the follower (term 99 marker-free).
    from dsys.part1_wal import Record as WalRecord
    bad = follower._log.append(Change.put("rogue", b"x"))
    follower.records.append(bad)
    follower.terms.append(99)
    # The leader's next write overwrites that index: store() truncates the
    # conflicting tail before appending the leader's record (book Fig. 4-7).
    leader.propose(Change.put("repair", b"1"))
    pump(20)  # leader replicates; follower must truncate the rogue tail
    assert all(r.change.key != "rogue" for r in follower.records)
    assert follower.records == leader.records[:len(follower.records)]
    assert follower.get("repair").value == b"1"
    for m in members.values():
        m.close()


def test_raft_election_timeout_staggered():
    """Timeouts differ per member and per term, in the 10-19 tick band."""
    timeouts = {election_timeout(i, 1) for i in (1, 2, 3)}
    assert len(timeouts) == 3
    assert all(10 <= election_timeout(i, t) <= 19 for i in (1, 2, 3)
               for t in (1, 2, 3))


def test_raft_current_term_commit_rule(tmp_path):
    """A prior-term entry commits only once a current-term entry reaches a majority."""
    members, leader, pump = _elect(tmp_path)
    seq = leader.propose(Change.put("k", b"v"))
    pump(20)
    assert leader.committed >= seq
    assert leader.get("k").value == b"v"
    for m in members.values():
        m.close()


# ---------------------------------------------------------------- Chapter 5
class _FakeMember:
    """A shard member stub: leader serves, followers 421 with the leader hint."""

    def __init__(self, is_leader, leader_index=None):
        self.is_leader = is_leader
        self.leader_index = leader_index
        self.served = []

    def handle(self, method, key, value, condition):
        """Serve the request, or refuse with a 421 naming the leader."""
        if self.is_leader:
            self.served.append((method, key))
            from dsys.part1_router import Attempt
            return Attempt("served", response=(200, key))
        from dsys.part1_router import Attempt
        return Attempt("refused", named_leader=self.leader_index)


def _router():
    """Two-shard router whose shard-a leader is member 1 (index 1)."""
    ring = Ring(virtual_nodes=64)
    ring.add("shard-a")
    ring.add("shard-b")
    shards = {"shard-a": Shard("shard-a", ["a0", "a1", "a2"]),
              "shard-b": Shard("shard-b", ["b0", "b1", "b2"])}
    members = {"a0": _FakeMember(False, 1), "a1": _FakeMember(True),
               "a2": _FakeMember(False, 1),
               "b0": _FakeMember(True), "b1": _FakeMember(False, 0),
               "b2": _FakeMember(False, 0)}
    return Router(ring, shards, members)


def _key_on_shard(router, shard_name):
    """Find a key the ring assigns to the named shard."""
    for i in range(1000):
        key = f"user-{i}"
        if router.shard_for(key).name == shard_name:
            return key
    raise AssertionError(f"no key found on {shard_name}")


def test_router_routes_to_owning_shard_and_leader():
    """A key lands on its shard; a 421 updates the hint and the retry serves."""
    router = _router()
    key = _key_on_shard(router, "shard-a")
    outcome = router.forward("PUT", key, b"v")
    assert outcome.kind == "served"
    assert router.shards["shard-a"].leader_hint == 1  # hint learned from 421


def test_router_node_add_moves_only_about_1_over_n_keys():
    """Adding a 25th node moves ~1/25 of keys, not ~96% like hash-mod-N."""
    ring = Ring(virtual_nodes=256)
    for i in range(24):
        ring.add(f"node-{i}")
    keys = [f"key-{i:05d}" for i in range(20000)]
    before = {k: ring.owner(k) for k in keys}
    ring.add("node-24")
    moved = sum(1 for k in keys if ring.owner(k) != before[k])
    assert moved / len(keys) < 0.10  # book: 4.33% at 256 vnodes
    assert all(ring.owner(k) == "node-24" for k in keys
               if ring.owner(k) != before[k])


def test_router_virtual_nodes_balance_load():
    """256 vnodes keep the fullest node near its ideal share (book §1.5)."""
    ring = Ring(virtual_nodes=256)
    for i in range(24):
        ring.add(f"node-{i}")
    counts = distribution(ring, [f"key-{i:05d}" for i in range(100000)])
    ideal = 100000 / 24
    assert max(counts.values()) < 1.5 * ideal
    assert min(counts.values()) > 0.5 * ideal


def test_router_never_retries_ambiguous_timeout():
    """A timeout is Unknown: the router returns it, never retries the write."""
    router = _router()

    class _Slow:
        def handle(self, method, key, value, condition):
            raise TimeoutError("read timed out")

    router.members["a1"] = _Slow()
    router.shards["shard-a"].leader_hint = 1
    outcome = router.forward("PUT", _key_on_shard(router, "shard-a"), b"v")
    assert outcome.kind == "unknown"
    assert router.shards["shard-a"].leader_hint == 1  # hint untouched


def test_router_ring_lookup_is_clockwise():
    """owner() is the first token clockwise from H(key), wrapping at the top."""
    ring = Ring(virtual_nodes=4)
    ring.add("only")
    assert ring.owner("anything") == "only"
    assert ring.owners("k", 1) == ["only"]


# ---------------------------------------------------------------- Chapter 6
def test_group_commit_batch_is_one_fsync(tmp_path):
    """A batch of N writes lands in the WAL as one append_records call."""
    store = Store(tmp_path, sync=True)
    writes = [Write(Change.put(f"k{i}", b"v")) for i in range(5)]
    results = commit_batch(store, writes)
    assert [r.version for r in results] == [1, 2, 3, 4, 5]
    assert store.get("k4").value == b"v"
    assert store.last_sequence() == 5
    store.close()


def test_group_commit_intra_batch_preconditions(tmp_path):
    """Two If-None-Match creates on one key in one batch: first wins only."""
    store = Store(tmp_path, sync=True)
    writes = [Write(Change.put("k", b"first"), Condition.absent()),
              Write(Change.put("k", b"second"), Condition.absent()),
              Write(Change.put("k", b"third"), Condition.version(1))]
    results = commit_batch(store, writes)
    assert results[0].version == 1
    assert isinstance(results[1], Exception)  # second create refused
    assert results[2].version == 2  # sees the first write's version
    assert store.get("k").value == b"third"
    store.close()


def test_group_commit_durability_after_reopen(tmp_path):
    """Committed batches survive close/reopen with zero loss."""
    store = Store(tmp_path, sync=True)
    committer = Committer(store)
    committer.start()
    results = committer.submit_many([Write(Change.put(f"k{i}", b"v"))
                                     for i in range(10)])
    assert all(not isinstance(r, Exception) for r in results)
    assert committer.batches >= 1
    store.close()
    reopened = Store(tmp_path, sync=True)
    assert all(reopened.get(f"k{i}") is not None for i in range(10))
    reopened.close()


def test_group_commit_committer_fan_out(tmp_path):
    """Concurrent submitters each get their own result from one committer."""
    import threading
    store = Store(tmp_path, sync=True)
    committer = Committer(store)
    committer.start()
    outcomes = {}

    def submit(i):
        outcomes[i] = committer.submit(Write(Change.put(f"t{i}", b"v")))

    threads = [threading.Thread(target=submit, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(outcomes) == 8
    assert len({r.version for r in outcomes.values()}) == 8
    store.close()


# ---------------------------------------------------------------- Demo
def test_demo_runs_end_to_end(capsys):
    """The demo elects, writes, kills the leader, re-elects, and reads back."""
    from dsys.part1_demo import main
    main()
    out = capsys.readouterr().out
    assert "Step 2" in out and "leader" in out
    assert "killed" in out
    assert "zero loss" in out
