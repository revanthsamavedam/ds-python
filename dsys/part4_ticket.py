"""Ticket booking system -- Chapter 20 of "Distributed Systems from the Ground Up".

Translates the book's seat inventory to stdlib-only Python: seats move
AVAILABLE -> HELD (temporary hold with expiry) -> BOOKED, holds are
atomic compare-and-swap style operations under one lock (so concurrent
holds can never double-book a seat), expired holds free the seat
immediately, and a waitlist takes over when a show sells out.
"""

import itertools
import threading
import time
from dataclasses import dataclass, field


@dataclass
class Seat:
    """One numbered seat and its hold/booking state."""
    seat_id: str
    tier: str
    price_minor: int
    state: str = "AVAILABLE"  # AVAILABLE | HELD | BOOKED
    hold_id: str = ""
    holder: str = ""
    hold_expires_at: float = 0.0
    booking_id: str = ""
    version: int = 1


@dataclass
class Hold:
    """A timed hold on one or more seats."""
    hold_id: str
    buyer: str
    seat_ids: list
    expires_at: float


@dataclass
class Booking:
    """A confirmed booking produced from a hold."""
    booking_id: str
    buyer: str
    seat_ids: list
    state: str = "CONFIRMED"


class SeatUnavailable(Exception):
    """Raised when a requested seat is held or booked by someone else."""


class HoldExpired(Exception):
    """Raised when confirming a hold whose lease has already lapsed."""


class TicketBooking:
    """Seat inventory with hold-then-confirm, expiry, and a waitlist."""

    def __init__(self, show_id, seat_ids, hold_ttl_seconds=600,
                 price_minor=12500, tier="orchestra"):
        """Create a show with the given seats, all AVAILABLE."""
        self.show_id = show_id
        self.hold_ttl_seconds = hold_ttl_seconds
        self._lock = threading.Lock()
        self._seats = {sid: Seat(sid, tier, price_minor) for sid in seat_ids}
        self._holds = {}       # hold_id -> Hold
        self._bookings = {}    # booking_id -> Booking
        self._idem = {}        # idempotency key -> booking_id
        self._waitlist = []    # buyers in join order
        self._counter = itertools.count(1)

    # -- public API -----------------------------------------------------
    def seat_map(self):
        """Return {seat_id: state} for every seat (expired holds read as free)."""
        with self._lock:
            now = time.monotonic()
            return {sid: ("AVAILABLE" if self._expired(seat, now) else seat.state)
                    for sid, seat in self._seats.items()}

    def hold(self, buyer, seat_ids, ttl_seconds=None):
        """Hold seats atomically: all requested seats, or none (409-style)."""
        ttl = self.hold_ttl_seconds if ttl_seconds is None else ttl_seconds
        with self._lock:
            now = time.monotonic()
            ordered = sorted(seat_ids)  # global lock order: no deadlock
            unavailable = [sid for sid in ordered
                           if sid not in self._seats
                           or not self._is_free(self._seats[sid], now)]
            if unavailable:
                raise SeatUnavailable(f"seats unavailable: {unavailable}")
            hold_id = f"hld_{next(self._counter):04d}"
            expires_at = now + ttl
            for sid in ordered:
                seat = self._seats[sid]
                seat.state, seat.hold_id = "HELD", hold_id
                seat.holder, seat.hold_expires_at = buyer, expires_at
                seat.version += 1
            self._holds[hold_id] = Hold(hold_id, buyer, list(ordered), expires_at)
            return self._holds[hold_id]

    def confirm(self, hold_id, idempotency_key):
        """Confirm a live hold into a booking; retries replay the original."""
        with self._lock:
            if idempotency_key in self._idem:
                return self._bookings[self._idem[idempotency_key]]
            hold = self._holds.get(hold_id)
            if hold is None:
                # Already released (e.g. expired and swept): the lease is gone.
                raise HoldExpired(f"hold {hold_id} expired; seat released")
            now = time.monotonic()
            if now >= hold.expires_at:
                self._release_hold(hold)
                raise HoldExpired(f"hold {hold_id} expired; seat released")
            booking_id = f"bkg_{next(self._counter):04d}"
            for sid in hold.seat_ids:
                seat = self._seats[sid]
                # Fencing predicate: only the live hold owner can confirm.
                if seat.hold_id != hold_id or seat.state != "HELD":
                    raise HoldExpired(f"seat {sid} no longer held by {hold_id}")
                seat.state, seat.booking_id = "BOOKED", booking_id
                seat.hold_id, seat.version = "", seat.version + 1
            booking = Booking(booking_id, hold.buyer, list(hold.seat_ids))
            self._bookings[booking_id] = booking
            self._idem[idempotency_key] = booking_id
            del self._holds[hold_id]
            return booking

    def release_expired(self):
        """Free every expired hold now and return the freed seat ids."""
        with self._lock:
            now = time.monotonic()
            freed = []
            for hold in list(self._holds.values()):
                if now >= hold.expires_at:
                    self._release_hold(hold)
                    freed.extend(hold.seat_ids)
            return freed

    def join_waitlist(self, buyer):
        """Join the waitlist; returns the buyer's 1-based position."""
        with self._lock:
            if buyer not in self._waitlist:
                self._waitlist.append(buyer)
            return self._waitlist.index(buyer) + 1

    def waitlist_position(self, buyer):
        """Return a buyer's waitlist position, or None if not waiting."""
        with self._lock:
            return (self._waitlist.index(buyer) + 1
                    if buyer in self._waitlist else None)

    def next_waitlisted(self):
        """Return the first waitlisted buyer, or None when the list is empty."""
        with self._lock:
            return self._waitlist[0] if self._waitlist else None

    def offer_to_waitlisted(self, seat_id):
        """Offer a freed seat to the first waitlisted buyer and hold it for them."""
        with self._lock:
            buyer = self._waitlist.pop(0) if self._waitlist else None
            if buyer is None:
                return None
        return self.hold(buyer, [seat_id])

    def booking(self, booking_id):
        """Return the booking record for the given id."""
        return self._bookings[booking_id]

    # -- internals ------------------------------------------------------
    def _expired(self, seat, now):
        """Check whether a HELD seat's lease has lapsed."""
        return seat.state == "HELD" and now >= seat.hold_expires_at

    def _is_free(self, seat, now):
        """Check whether a seat is claimable right now (expiry counts as free)."""
        return seat.state == "AVAILABLE" or self._expired(seat, now)

    def _release_hold(self, hold):
        """Release a hold's seats back to AVAILABLE (caller holds the lock)."""
        for sid in hold.seat_ids:
            seat = self._seats[sid]
            if seat.hold_id == hold.hold_id and seat.state == "HELD":
                seat.state, seat.hold_id = "AVAILABLE", ""
                seat.holder, seat.hold_expires_at = "", 0.0
                seat.version += 1
        self._holds.pop(hold.hold_id, None)
