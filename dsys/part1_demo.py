"""Demo: a 3-node replicated KV end to end (Chapters 1-4).

`python3 -m dsys.part1_demo` — elects a leader, writes a key, kills the
leader, elects a new leader, and shows the read still works. Pure
in-process Raft message passing; no real network.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

from .part1_raft import Member
from .part1_wal import Change

IDS = [1, 2, 3]


class Driver:
    """Drives Raft members: ticks clocks and delivers queued messages."""

    def __init__(self, root: Path):
        self.members = {i: Member(root / f"member-{i}", i,
                                  [j for j in IDS if j != i])
                        for i in IDS}
        self.network: list = []

    def tick_all(self) -> None:
        """Advance every live member one tick and queue its outgoing messages."""
        for member in list(self.members.values()):
            self.network.extend(member.tick())

    def deliver_all(self) -> None:
        """Deliver every queued message, queuing any replies it produces."""
        pending, self.network = self.network, []
        for outgoing in pending:
            target = self.members.get(outgoing.to)
            if target is None:
                continue  # message to a dead member is lost
            self.network.extend(target.handle(outgoing.message))

    def pump(self, rounds: int = 60) -> None:
        """Alternate ticks and deliveries for a bounded number of rounds."""
        for _ in range(rounds):
            self.tick_all()
            self.deliver_all()

    def leader(self) -> Member | None:
        """Return the current leader, or None while an election is running."""
        leaders = [m for m in self.members.values() if m.role == "leader"]
        return leaders[0] if leaders else None

    def wait_for_leader(self) -> Member:
        """Pump until some member leads; raises when no leader appears."""
        for _ in range(200):
            self.pump(5)
            if self.leader() is not None:
                return self.leader()
        raise RuntimeError("no leader elected")

    def write(self, key: str, value: bytes) -> int:
        """Propose a write on the leader and pump until it commits."""
        leader = self.leader()
        assert leader is not None, "no leader to write to"
        sequence = leader.propose(Change.put(key, value))
        for _ in range(200):
            self.pump(3)
            if leader.committed >= sequence:
                return sequence
        raise RuntimeError(f"write {key} never committed")

    def kill(self, member_id: int) -> None:
        """Crash a member: drop it from the live set (its disk files remain)."""
        member = self.members.pop(member_id)
        member.close()
        print(f"  [crash] member {member_id} killed (SIGKILL) — "
              f"its WAL stays on disk")


def main() -> None:
    """Run the end-to-end demo, printing each step."""
    with tempfile.TemporaryDirectory(prefix="dsys-demo-") as tmp:
        driver = Driver(Path(tmp))
        print("Step 1: three Raft members boot as followers (term 0).")
        leader = driver.wait_for_leader()
        print(f"Step 2: member {leader.id} wins election — leader, "
              f"term {leader.term}.")
        seq = driver.write("cart-41", b"tea,milk,bread")
        print(f"Step 3: PUT cart-41 committed at sequence {seq} on a "
              f"majority (2 of 3).")
        entry = leader.get("cart-41")
        print(f"Step 4: GET cart-41 on the leader -> "
              f"{entry.value.decode()!r} (version {entry.version}).")
        old_leader = leader.id
        driver.kill(old_leader)
        print("Step 5: remaining members notice the silence and elect "
              "a new leader...")
        new_leader = driver.wait_for_leader()
        print(f"Step 6: member {new_leader.id} is the new leader, "
              f"term {new_leader.term} (old term {leader.term} fenced).")
        seq2 = driver.write("cart-42", b"coffee")
        print(f"Step 7: PUT cart-42 committed at sequence {seq2} under "
              f"the new leader.")
        for key in ("cart-41", "cart-42"):
            entry = new_leader.get(key)
            print(f"Step 8: GET {key} on the new leader -> "
                  f"{entry.value.decode()!r} (version {entry.version}).")
        print("Done: the acknowledged write survived the leader kill — "
              "zero loss, reads still work.")


if __name__ == "__main__":
    main()
