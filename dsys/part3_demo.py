"""Part III demo: one end-to-end pass across chapters 14-18.

Run: python3 -m dsys.part3_demo
"""

import tempfile

from dsys.part3_url_shortener import Shortener
from dsys.part3_news_feed import FeedService
from dsys.part3_object_store import ObjectStore
from dsys.part3_video import Video, ABRPlayer
from dsys.part3_chat import ChatServer, ChatClient


def main():
    print("== Chapter 14: URL Shortener ==")
    short = Shortener()
    code = short.create("https://example.org/docs/systems/design?ref=2026")
    print(f"shortened -> sho.rt/{code}")
    print(f"redirect -> {short.click(code)} (clicks: {short.click_count(code)})")

    print("== Chapter 15: News Feed ==")
    feed = FeedService()
    feed.follow("revanth", "ada")
    feed.publish("ada", "Shipped the new release with hybrid fan-out.")
    feed.publish("revanth", "Reading chapter 15 today.")
    items, _ = feed.get_feed("revanth")
    for post in items:
        print(f"feed: {post['author_id']}: {post['body']}")

    print("== Chapter 16: Object Store ==")
    with tempfile.TemporaryDirectory() as tmp:
        store = ObjectStore(tmp)
        store.put("media", "hello.txt", b"hello, object store!")
        print(f"fetched -> {store.get('media', 'hello.txt')!r}")

    print("== Chapter 17: Video Streaming ==")
    video = Video("v1", b"0123456789abcdef" * 4096, duration_seconds=40)
    player = ABRPlayer()
    for index, speed in enumerate([6000, 6000, 1500, 700]):
        kbps, chunk = player.play_segment(video, index, measured_kbps=speed)
        print(f"segment {index}: link {speed} kbps -> {kbps} kbps "
              f"({len(chunk)} bytes)")

    print("== Chapter 18: Real-Time Chat ==")
    server = ChatServer()
    server.create_room("301", ["alice", "bob"])
    server.send("301", "alice", "are you coming?", client_id="m1")
    server.send("301", "bob", "on my way", client_id="m2")
    phone = ChatClient(server, "bob", "301")
    phone.reconnect()
    for message in phone.shown:
        print(f"chat #{message['seq']} {message['sender']}: {message['body']}")
    print("Part III demo complete.")


if __name__ == "__main__":
    main()
