"""End-to-end demo for Part IV (chapters 19-21).

Run: python3 -m dsys.part4_demo
"""

import time

from dsys.part4_payment import PaymentSystem
from dsys.part4_ride import RideHailing
from dsys.part4_ticket import TicketBooking


def main():
    """Run a short end-to-end demo across the three Part IV modules."""
    print("== Part IV demo: payment, tickets, ride hailing ==")

    # Chapter 19: charge with a retry -- same idempotency key, charged once.
    print("\n-- 19. Payment System --")
    pay = PaymentSystem({"ada": 10000, "shop": 0})
    first = pay.charge("order-7", "ada", "shop", 4000, "EUR", fee_minor=116)
    print(f"charge order-7: {first}")
    retry = pay.charge("order-7", "ada", "shop", 4000, "EUR", fee_minor=116)
    print(f"retry order-7:  {retry}  (same result, no second charge)")
    print(f"balances: ada={pay.balance('ada')}, shop={pay.balance('shop')}, "
          f"fee={pay.balance('platform_fee')}, ledger total={pay.ledger_total()}")
    assert pay.balance("ada") == 6000 and pay.ledger_total() == 0

    # Chapter 20: hold a seat, then confirm it.
    print("\n-- 20. Ticket Booking System --")
    show = TicketBooking(show_id=881, seat_ids=["A1", "A2", "A3"],
                         hold_ttl_seconds=600)
    hold = show.hold("ada", ["A1", "A2"])
    print(f"hold {hold.hold_id}: seats {hold.seat_ids} for ada")
    try:
        show.hold("bob", ["A1"])
    except Exception as exc:  # noqa: BLE001 - demo prints the rejection
        print(f"bob tries A1: rejected ({exc})")
    booking = show.confirm(hold.hold_id, "book-1")
    print(f"confirmed: {booking.booking_id} seats {booking.seat_ids} "
          f"state {booking.state}")
    print(f"seat map: {show.seat_map()}")

    # Chapter 21: dispatch the nearest driver.
    print("\n-- 21. Ride Hailing Dispatch --")
    dispatch = RideHailing(offer_ttl_seconds=15)
    dispatch.update_location("7056", 38.7223, -9.1393)
    dispatch.update_location("19862", 38.7160, -9.1400)
    ride = dispatch.request_ride("ada", (38.7169, -9.1399), (38.7742, -9.1342),
                                 "ride-1")
    print(f"ride {ride.ride_id}: state={ride.state}, "
          f"offered to driver {ride.driver_id}, fare={ride.fare_minor} minor units")
    accepted = dispatch.accept(ride.ride_id, ride.driver_id, ride.offer_id)
    print(f"driver {ride.driver_id} accepts: {accepted}")
    dispatch.advance(ride.ride_id, "ARRIVING")
    dispatch.advance(ride.ride_id, "IN_PROGRESS")
    dispatch.advance(ride.ride_id, "COMPLETED")
    print(f"ride {ride.ride_id}: state={dispatch.ride(ride.ride_id).state}")
    print("\nDemo complete: charged once, seat booked, ride completed.")


if __name__ == "__main__":
    main()
