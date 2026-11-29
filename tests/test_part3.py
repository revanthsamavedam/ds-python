"""Tests for Part III (chapters 14-18). In-memory / tmp dirs only."""

import pytest

from dsys.part3_url_shortener import (
    Shortener, base62_encode, base62_decode, make_code,
    LinkNotFound, LinkGone, AliasConflict,
)
from dsys.part3_news_feed import FeedService
from dsys.part3_object_store import ObjectStore, ObjectNotFound
from dsys.part3_video import Video, ABRPlayer, LADDER_KBPS
from dsys.part3_chat import ChatServer, ChatClient


# --- Chapter 14: URL shortener -------------------------------------------

def test_base62_round_trip_boundaries():
    assert base62_encode(0) == "0"
    assert base62_decode(base62_encode(1_000_000)) == 1_000_000
    assert base62_encode(1_000_000) == "4C92"
    assert base62_decode("zzzzzzz") == 62 ** 7 - 1
    assert base62_decode(base62_encode(62 ** 7 - 1)) == 62 ** 7 - 1


def test_shortener_round_trip_and_clicks():
    short = Shortener()
    code = short.create("https://example.org/docs")
    assert len(code) == 7
    assert short.resolve(code) == "https://example.org/docs"
    assert short.click(code) == "https://example.org/docs"
    assert short.click_count(code) == 1
    with pytest.raises(LinkNotFound):
        short.resolve("nope404")


def test_shortener_alias_collision_and_idempotent_create():
    short = Shortener()
    assert short.create("https://example.org/a", alias="my-link") == "my-link"
    with pytest.raises(AliasConflict):
        short.create("https://example.org/b", alias="my-link")
    url = "https://example.org/same"
    assert short.create(url) == short.create(url)  # same URL, same code
    key = "idem-1"
    c1 = short.create("https://example.org/x", idempotency_key=key)
    c2 = short.create("https://example.org/x", idempotency_key=key)
    assert c1 == c2


def test_shortener_expiry_and_block():
    now = [1_000_000.0]
    short = Shortener(clock=lambda: now[0])
    code = short.create("https://example.org/soon", ttl_seconds=60)
    now[0] += 61
    with pytest.raises(LinkGone):
        short.resolve(code)
    code2 = short.create("https://example.org/bad")
    short.block(code2)
    with pytest.raises(LinkGone):
        short.resolve(code2)


def test_shortener_codes_are_unique():
    short = Shortener()
    codes = {short.create(f"https://example.org/{i}") for i in range(500)}
    assert len(codes) == 500


# --- Chapter 15: news feed -----------------------------------------------

def _feed():
    clock = [1_700_000_000_000]
    def tick():
        clock[0] += 1
        return clock[0]
    return FeedService(celebrity_cutoff=2, clock=tick)


def test_feed_merge_order_and_read_own_writes():
    feed = _feed()
    feed.follow("reader", "ada")
    feed.follow("reader", "dan")
    feed.publish("dan", "first")
    feed.publish("ada", "second")
    feed.publish("reader", "mine")
    items, _ = feed.get_feed("reader")
    bodies = [p["body"] for p in items]
    assert bodies == ["mine", "second", "first"]
    assert items[0]["author_id"] == "reader"  # author read-own-writes


def test_feed_cursor_pagination_no_duplicates():
    feed = _feed()
    feed.follow("reader", "ada")
    for i in range(5):
        feed.publish("ada", f"post {i}")
    page1, cursor = feed.get_feed("reader", limit=2)
    assert len(page1) == 2 and cursor
    page2, cursor2 = feed.get_feed("reader", limit=2, cursor=cursor)
    page3, _ = feed.get_feed("reader", limit=2, cursor=cursor2)
    ids = [p["post_id"] for p in page1 + page2 + page3]
    assert len(ids) == 5 and len(set(ids)) == 5  # no dupes, no skips


def test_feed_celebrity_pull_merge_and_unfollow_filter():
    feed = _feed()  # cutoff 2: an author with 3 followers is a celebrity
    for fan in ("f1", "f2", "f3"):
        feed.follow(fan, "celeb")
    feed.follow("reader", "celeb")
    feed.follow("reader", "ada")
    feed.publish("celeb", "big news")
    feed.publish("ada", "small news")
    items, _ = feed.get_feed("reader")
    assert [p["body"] for p in items] == ["small news", "big news"] or \
        {p["body"] for p in items} == {"big news", "small news"}
    assert any(p["body"] == "big news" for p in items)  # pulled, not pushed
    feed.unfollow("reader", "ada")
    feed.delete_post(items[0]["post_id"])
    items2, _ = feed.get_feed("reader")
    assert all(p["author_id"] != "ada" for p in items2)


def test_feed_deleted_post_hidden():
    feed = _feed()
    feed.follow("reader", "ada")
    pid = feed.publish("ada", "gone soon")
    feed.publish("ada", "stays")
    feed.delete_post(pid)
    items, _ = feed.get_feed("reader")
    assert [p["body"] for p in items] == ["stays"]


# --- Chapter 16: object store --------------------------------------------

def test_object_store_put_get_and_range(tmp_path):
    store = ObjectStore(str(tmp_path))
    data = b"hello world, this is a video" * 1000
    store.put("bkt", "video.mp4", data)
    assert store.get("bkt", "video.mp4") == data
    assert store.get("bkt", "video.mp4", start=0, end=5) == b"hello"
    with pytest.raises(ObjectNotFound):
        store.get("bkt", "missing")


def test_object_store_versioning():
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        store = ObjectStore(tmp)
        v1 = store.put("bkt", "doc.txt", b"version one")
        v2 = store.put("bkt", "doc.txt", b"version two")
        assert store.get("bkt", "doc.txt") == b"version two"
        assert store.get("bkt", "doc.txt", version=v1) == b"version one"
        assert store.list_versions("bkt", "doc.txt") == [v1, v2]
        store.delete("bkt", "doc.txt")
        with pytest.raises(ObjectNotFound):
            store.get("bkt", "doc.txt")
        assert store.get("bkt", "doc.txt", version=v2) == b"version two"


def test_object_store_chunked_multipart_reassembly(tmp_path):
    store = ObjectStore(str(tmp_path))
    parts = [bytes([i]) * 70000 for i in range(3)]  # each > one chunk
    upload = store.init_multipart("bkt", "big.bin")
    for n, part in enumerate(parts, 1):
        store.upload_part(upload, n, part)
    store.complete_multipart(upload)
    assert store.get("bkt", "big.bin") == b"".join(parts)


def test_object_store_presigned_token(tmp_path):
    now = [1_000_000.0]
    store = ObjectStore(str(tmp_path), clock=lambda: now[0])
    token = store.presigned_token("secret", "bkt", "k.txt", ttl_seconds=60)
    assert store.verify_token("secret", "bkt", "k.txt", token)
    assert not store.verify_token("secret", "bkt", "other.txt", token)
    now[0] += 61
    assert not store.verify_token("secret", "bkt", "k.txt", token)


def test_object_store_dedupe_and_prefix_list(tmp_path):
    store = ObjectStore(str(tmp_path))
    store.put("bkt", "a/one.txt", b"same bytes")
    store.put("bkt", "a/two.txt", b"same bytes")
    assert len(store._chunks) == 1  # content-addressed dedupe
    assert store.list_prefix("bkt", "a/") == ["a/one.txt", "a/two.txt"]


# --- Chapter 17: video ----------------------------------------------------

def _video():
    return Video("v1", b"0123456789abcdef" * 4096, duration_seconds=40)


def test_video_range_reads_and_seek():
    video = _video()
    assert video.segment_count == 10  # 40 s / 4 s segments
    seg = video.segment(3, 400)
    assert len(seg) == 4096
    blob = video.read_range(0, 100, kbps=400)
    assert len(blob) == 100
    assert video.read_range(4096, 8192, kbps=400) == video.segment(1, 400)
    assert video.segment_for_timestamp(17) == 4
    assert video.segment_for_timestamp(0) == 0
    assert "BANDWIDTH=2500000" in video.manifest()


def test_video_bitrate_switch_down_fast_up_slow():
    player = ABRPlayer()
    assert player.choose_rung(6000, buffer_seconds=8.0) == 400  # cold start
    assert player.choose_rung(6000, buffer_seconds=8.0) == 2500  # step up
    assert player.choose_rung(1500, buffer_seconds=6.0) == 1200  # down fast
    assert player.choose_rung(6000, buffer_seconds=8.0) == 1200  # 1st healthy
    assert player.choose_rung(6000, buffer_seconds=8.0) == 2500  # 2nd: up


def test_video_resume_and_play_segment():
    video = _video()
    player = ABRPlayer()
    kbps, data = player.play_segment(video, 0, measured_kbps=6000)
    assert kbps == 400 and len(data) == 4096  # starts on the lowest rung
    index, offset = player.resume_from(8192)
    assert index == 2 and offset == 0
    index, offset = player.resume_from(9000)
    assert index == 2 and offset == 808


# --- Chapter 18: chat ------------------------------------------------------

def _server_with_messages():
    server = ChatServer()
    server.create_room("301", ["alice", "bob"])
    for i, body in enumerate(["are you coming?", "hello?", "we are starting",
                              "table 4"], 1):
        server.send("301", "bob", body, client_id=f"c{i}")
    return server


def test_chat_ordering_and_cursor_rule():
    server = _server_with_messages()
    phone = ChatClient(server, "alice", "301")
    assert phone.receive(server.messages_after("301", 0)[0]) == "shown"
    assert phone.receive(server.messages_after("301", 3)[0]) == "gap"
    assert [m["body"] for m in phone.shown] == ["are you coming?"]
    phone.reconnect()
    assert [m["body"] for m in phone.shown] == [
        "are you coming?", "hello?", "we are starting", "table 4"]
    assert phone.cursor == 4


def test_chat_reconnect_catch_up_after_offline():
    server = _server_with_messages()
    phone = ChatClient(server, "alice", "301")
    phone.receive(server.messages_after("301", 0)[0])  # online, sees msg 1
    # Offline while 2, 3, 4 commit; on reconnect the cursor replays them.
    missed = phone.reconnect()
    assert [m["seq"] for m in missed] == [2, 3, 4]
    assert phone.cursor == 4
    # A duplicate redelivery (lost ack) is discarded.
    assert phone.receive(server.messages_after("301", 2)[0]) == "duplicate"
    assert len(phone.shown) == 4


def test_chat_exactly_once_send_via_client_id():
    server = ChatServer()
    server.create_room("301", ["alice", "bob"])
    first = server.send("301", "alice", "on my way", client_id="u9a1")
    retry = server.send("301", "alice", "on my way", client_id="u9a1")
    assert first is retry and first["seq"] == 1
    assert len(server.messages_after("301", 0)) == 1


def test_chat_presence_and_read_watermark():
    now = [1_000_000.0]
    server = ChatServer(clock=lambda: now[0])
    server.set_presence("alice", True)
    assert server.is_online("alice")
    now[0] += 31  # heartbeat lease (30 s) expired
    assert not server.is_online("alice")
    server.mark_read("alice", "301", 3)
    server.mark_read("alice", "301", 2)  # watermarks never move backwards
    assert server.read_watermark("alice", "301") == 3
