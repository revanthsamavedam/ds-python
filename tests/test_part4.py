"""Tests for Part IV (chapters 19-21): payment, tickets, ride hailing.

In-memory state only; concurrency tests use real threads.
Run: python3 -m pytest tests/test_part4.py -q
"""

import threading
import time

import pytest

from dsys.part4_payment import IdempotencyConflict, PaymentSystem
from dsys.part4_ride import RideHailing, fare_for, haversine_km
from dsys.part4_ticket import HoldExpired, SeatUnavailable, TicketBooking


# ---------------------------------------------------------------- ch 19
def test_payment_retry_same_key_charges_once():
    """Retrying with the same idempotency key charges the payer only once."""
    pay = PaymentSystem({"ada": 10000, "shop": 0})
    first = pay.charge("order-7", "ada", "shop", 4000, "EUR", fee_minor=116)
    retry = pay.charge("order-7", "ada", "shop", 4000, "EUR", fee_minor=116)
    assert first == retry
    assert pay.balance("ada") == 6000
    assert pay.balance("shop") == 3884
    assert pay.balance("platform_fee") == 116
    assert len(pay.ledger()) == 3  # one debit + two credits, not six


def test_payment_ledger_always_balances():
    """Every transfer is a balanced debit+credit pair; the ledger sums to zero."""
    pay = PaymentSystem({"ada": 10000, "shop": 0, "bob": 5000})
    pay.charge("k1", "ada", "shop", 4000, "EUR", fee_minor=116)
    pay.charge("k2", "bob", "shop", 1000, "EUR")
    pay.refund("pay_0001", 4000)
    assert pay.ledger_total() == 0
    for entry in pay.ledger():
        assert entry.delta_minor != 0
    # Full refund restores the original balances exactly.
    assert pay.balance("ada") == 10000
    assert pay.balance("shop") == 1000


def test_payment_key_reuse_with_different_payload_rejected():
    """Reusing a key with a different amount is rejected, not double-charged."""
    pay = PaymentSystem({"ada": 10000, "shop": 0})
    pay.charge("order-7", "ada", "shop", 4000, "EUR")
    with pytest.raises(IdempotencyConflict):
        pay.charge("order-7", "ada", "shop", 40000, "EUR")
    assert pay.balance("ada") == 6000


def test_payment_decline_is_cached_and_refund_capped():
    """A cached decline replays as failed, and refunds cannot exceed capture."""
    pay = PaymentSystem({"ada": 1000, "shop": 0})
    first = pay.charge("order-8", "ada", "shop", 9000, "EUR")
    assert first["state"] == "failed"
    assert pay.charge("order-8", "ada", "shop", 9000, "EUR")["state"] == "failed"
    assert pay.balance("ada") == 1000  # never charged
    pay2 = PaymentSystem({"ada": 10000, "shop": 0})
    pay2.charge("k1", "ada", "shop", 4000, "EUR")
    with pytest.raises(ValueError):
        pay2.refund("pay_0001", 4001)
    partial = pay2.refund("pay_0001", 1500)
    assert partial["state"] == "partially_refunded"
    assert pay2.ledger_total() == 0


def test_payment_concurrent_retries_charge_once():
    """Ten threads retrying the same key produce exactly one charge."""
    pay = PaymentSystem({"ada": 10000, "shop": 0})
    results = []

    def worker():
        results.append(pay.charge("order-7", "ada", "shop", 4000, "EUR"))

    threads = [threading.Thread(target=worker) for _ in range(10)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert all(r["state"] == "succeeded" for r in results)
    assert pay.balance("ada") == 6000
    assert len(pay.ledger()) == 2


# ---------------------------------------------------------------- ch 20
def test_ticket_hold_then_confirm():
    """A held seat confirms into a booking and leaves the seat map as BOOKED."""
    show = TicketBooking(show_id=881, seat_ids=["A1", "A2", "A3"])
    hold = show.hold("ada", ["A1", "A2"])
    assert show.seat_map()["A1"] == "HELD"
    booking = show.confirm(hold.hold_id, "book-1")
    assert booking.state == "CONFIRMED" and booking.seat_ids == ["A1", "A2"]
    assert show.seat_map()["A1"] == "BOOKED"
    # Idempotent replay of the same confirmation returns the same booking.
    assert show.confirm(hold.hold_id, "book-1").booking_id == booking.booking_id


def test_ticket_concurrent_holds_never_double_book():
    """Twenty threads racing for one seat produce exactly one winning hold."""
    show = TicketBooking(show_id=881, seat_ids=["A1"])
    winners = []
    errors = []

    def worker(buyer):
        try:
            winners.append(show.hold(buyer, ["A1"]))
        except SeatUnavailable as exc:
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(f"buyer{i}",))
               for i in range(20)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(winners) == 1
    assert len(errors) == 19
    assert show.seat_map()["A1"] == "HELD"


def test_ticket_multi_seat_hold_is_atomic():
    """A multi-seat hold takes all seats or none; a clash rolls everything back."""
    show = TicketBooking(show_id=881, seat_ids=["A1", "A2", "A3"])
    show.hold("ada", ["A2"])
    with pytest.raises(SeatUnavailable):
        show.hold("bob", ["A1", "A2", "A3"])
    assert show.seat_map()["A1"] == "AVAILABLE"
    assert show.seat_map()["A3"] == "AVAILABLE"


def test_ticket_expired_hold_frees_seat_and_late_confirm_fails():
    """An expired hold frees the seat immediately; a late confirm is refused."""
    show = TicketBooking(show_id=881, seat_ids=["A1"], hold_ttl_seconds=0.2)
    hold = show.hold("ada", ["A1"])
    time.sleep(0.3)
    assert show.seat_map()["A1"] == "AVAILABLE"  # no sweeper needed
    assert show.release_expired() == ["A1"]
    with pytest.raises(HoldExpired):
        show.confirm(hold.hold_id, "book-late")
    assert show.hold("bob", ["A1"]).buyer == "bob"


def test_ticket_waitlist_on_sellout():
    """A sold-out show queues buyers; the first in line is offered a freed seat."""
    show = TicketBooking(show_id=881, seat_ids=["A1"], hold_ttl_seconds=0.2)
    show.hold("ada", ["A1"])
    assert show.join_waitlist("bob") == 1
    assert show.join_waitlist("carol") == 2
    assert show.waitlist_position("carol") == 2
    time.sleep(0.3)
    show.release_expired()
    offered = show.offer_to_waitlisted("A1")
    assert offered is not None and offered.buyer == "bob"
    assert show.waitlist_position("carol") == 1


# ---------------------------------------------------------------- ch 21
def test_ride_dispatch_picks_nearest_driver():
    """Dispatch offers the ride to the nearest available driver within radius."""
    dispatch = RideHailing()
    dispatch.update_location("far", 38.7300, -9.1399)
    dispatch.update_location("near", 38.7170, -9.1399)
    dispatch.update_location("mid", 38.7200, -9.1399)
    ride = dispatch.request_ride("ada", (38.7169, -9.1399), (38.7742, -9.1342),
                                 "ride-1")
    assert ride.state == "OFFERED"
    assert ride.driver_id == "near"
    assert ride.fare_minor == fare_for((38.7169, -9.1399), (38.7742, -9.1342))
    assert ride.fare_minor > 250  # base fare plus distance


def test_ride_offer_timeout_redispatches():
    """An unanswered offer expires and the ride is re-offered to the next driver."""
    dispatch = RideHailing(offer_ttl_seconds=0.2)
    dispatch.update_location("first", 38.7170, -9.1399)
    dispatch.update_location("second", 38.7180, -9.1399)
    ride = dispatch.request_ride("ada", (38.7169, -9.1399), (38.7742, -9.1342),
                                 "ride-1")
    assert ride.driver_id == "first"
    first_offer = ride.offer_id
    time.sleep(0.3)
    expired = dispatch.expire_offers()
    assert [ride.ride_id] == expired
    ride = dispatch.ride(ride.ride_id)
    assert ride.state == "OFFERED" and ride.driver_id == "second"
    # The first driver's late acceptance is refused.
    assert dispatch.accept(ride.ride_id, "first", first_offer) is False
    assert dispatch.accept(ride.ride_id, "second", ride.offer_id) is True
    assert dispatch.ride(ride.ride_id).state == "ACCEPTED"


def test_ride_decline_redispatches_and_stale_driver_vanishes():
    """A decline re-dispatches at once; a driver silent for 15s is invisible."""
    dispatch = RideHailing()
    dispatch.update_location("first", 38.7170, -9.1399)
    dispatch.update_location("second", 38.7180, -9.1399)
    ride = dispatch.request_ride("ada", (38.7169, -9.1399), (38.7742, -9.1342),
                                 "ride-1")
    assert dispatch.decline(ride.ride_id, "first", ride.offer_id) is True
    assert dispatch.ride(ride.ride_id).driver_id == "second"
    # A driver whose heartbeat is stale never appears in nearby results.
    dispatch.update_location("ghost", 38.7169, -9.1399)
    dispatch._drivers["ghost"].last_seen -= 20  # simulate 20s of silence
    names = [d.driver_id for _dist, d in dispatch.nearby_drivers((38.7169, -9.1399))]
    assert "ghost" not in names


def test_ride_idempotent_retry_and_trip_states():
    """A retried ride request summons one vehicle; the trip runs to COMPLETED."""
    dispatch = RideHailing()
    dispatch.update_location("7056", 38.7170, -9.1399)
    pickup, dropoff = (38.7169, -9.1399), (38.7742, -9.1342)
    first = dispatch.request_ride("ada", pickup, dropoff, "ride-1")
    again = dispatch.request_ride("ada", pickup, dropoff, "ride-1")
    assert first.ride_id == again.ride_id
    assert dispatch.accept(first.ride_id, "7056", first.offer_id) is True
    assert dispatch.advance(first.ride_id, "ARRIVING").state == "ARRIVING"
    assert dispatch.advance(first.ride_id, "IN_PROGRESS").state == "IN_PROGRESS"
    with pytest.raises(ValueError):
        dispatch.advance(first.ride_id, "ARRIVING")  # no going backwards
    assert dispatch.advance(first.ride_id, "COMPLETED").state == "COMPLETED"
    # No driver at all within radius means NO_DRIVER, not a crash.
    empty = RideHailing()
    ride = empty.request_ride("bob", pickup, dropoff, "ride-9")
    assert ride.state == "NO_DRIVER"


def test_ride_haversine_and_fare_are_sane():
    """Distance and fare math: same point is free of distance, far is dearer."""
    assert haversine_km((38.7169, -9.1399), (38.7169, -9.1399)) == 0.0
    near = fare_for((38.7169, -9.1399), (38.7200, -9.1399))
    far = fare_for((38.7169, -9.1399), (38.7742, -9.1342))
    assert 250 < near < far
