"""Ride hailing dispatch -- Chapter 21 of "Distributed Systems from the Ground Up".

Translates the book's dispatch design to stdlib-only Python: drivers
heartbeat GPS positions into an in-memory spatial grid (stale drivers
vanish after a 15-second TTL), riders are matched to the nearest
available driver within a radius, each ride is offered to exactly one
driver at a time with a 15-second accept timeout, and a timeout or
decline re-dispatches to the next-nearest driver. Pricing is simple
distance-based (base fare + per-km rate, no surge).
"""

import itertools
import math
import threading
import time
from dataclasses import dataclass, field

EARTH_RADIUS_KM = 6371.0
HEARTBEAT_TTL_SECONDS = 15.0
OFFER_TTL_SECONDS = 15.0
BASE_FARE_MINOR = 250       # 2.50 in minor units
PER_KM_MINOR = 150          # 1.50 per km
CELL_DEGREES = 0.01         # ~1.1 km grid cells for the spatial index


@dataclass
class Driver:
    """One driver's last known position and availability."""
    driver_id: str
    lat: float
    lon: float
    available: bool = True
    last_seen: float = 0.0


@dataclass
class Ride:
    """One trip and its lifecycle state."""
    ride_id: str
    rider_id: str
    pickup: tuple
    dropoff: tuple
    state: str = "REQUESTED"  # REQUESTED|OFFERED|ACCEPTED|ARRIVING|IN_PROGRESS|COMPLETED|CANCELLED|NO_DRIVER
    driver_id: str = ""
    offer_id: str = ""
    offer_expires_at: float = 0.0
    fare_minor: int = 0
    version: int = 1
    tried: set = field(default_factory=set)  # drivers already offered this ride


def haversine_km(a, b):
    """Return the great-circle distance in km between two (lat, lon) points."""
    lat1, lon1, lat2, lon2 = map(math.radians, (a[0], a[1], b[0], b[1]))
    dlat, dlon = lat2 - lat1, lon2 - lon1
    h = (math.sin(dlat / 2) ** 2
         + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2) ** 2)
    return 2 * EARTH_RADIUS_KM * math.asin(math.sqrt(h))


def fare_for(pickup, dropoff):
    """Return the surge-free fare: base fare plus per-km rate on trip distance."""
    return BASE_FARE_MINOR + round(PER_KM_MINOR * haversine_km(pickup, dropoff))


class RideHailing:
    """Geospatial matching and exclusive serialized dispatch."""

    def __init__(self, offer_ttl_seconds=OFFER_TTL_SECONDS):
        """Create a dispatcher with the given per-offer accept timeout."""
        self.offer_ttl_seconds = offer_ttl_seconds
        self._lock = threading.Lock()
        self._drivers = {}     # driver_id -> Driver
        self._cells = {}       # (cell_lat, cell_lon) -> set[driver_id]
        self._rides = {}       # ride_id -> Ride
        self._idem = {}        # idempotency key -> ride_id
        self._counter = itertools.count(1)

    # -- driver heartbeats / spatial index ------------------------------
    def update_location(self, driver_id, lat, lon, available=True):
        """Record a driver heartbeat; stale drivers vanish after the TTL."""
        with self._lock:
            now = time.monotonic()
            old = self._drivers.get(driver_id)
            if old is not None:
                self._cells.get(self._cell(old.lat, old.lon), set()).discard(driver_id)
            self._drivers[driver_id] = Driver(driver_id, lat, lon, available, now)
            self._cells.setdefault(self._cell(lat, lon), set()).add(driver_id)

    def nearby_drivers(self, pickup, radius_km=5.0):
        """Return available, fresh drivers within radius, nearest first."""
        with self._lock:
            now = time.monotonic()
            cell = self._cell(*pickup)
            candidates = set()
            # Center cell + 8 neighbours: a driver across a border is never missed.
            for dlat in (-1, 0, 1):
                for dlon in (-1, 0, 1):
                    candidates |= self._cells.get((cell[0] + dlat, cell[1] + dlon), set())
            found = []
            for driver_id in candidates:
                driver = self._drivers[driver_id]
                if not driver.available:
                    continue
                if now - driver.last_seen > HEARTBEAT_TTL_SECONDS:
                    continue  # silent driver: TTL lease already expired
                dist = haversine_km(pickup, (driver.lat, driver.lon))
                if dist <= radius_km:
                    found.append((dist, driver))
            return sorted(found, key=lambda item: item[0])

    # -- ride lifecycle ---------------------------------------------------
    def request_ride(self, rider_id, pickup, dropoff, idempotency_key,
                     radius_km=5.0):
        """Request a ride; retries with the same key return the original ride."""
        with self._lock:
            if idempotency_key in self._idem:
                return self._rides[self._idem[idempotency_key]]
            ride_id = f"ride_{next(self._counter):04d}"
            ride = Ride(ride_id, rider_id, pickup, dropoff,
                        fare_minor=fare_for(pickup, dropoff))
            self._rides[ride_id] = ride
            self._idem[idempotency_key] = ride_id
        self._offer_next(ride, radius_km)
        return ride

    def accept(self, ride_id, driver_id, offer_id):
        """Accept the live offer; only the offered driver, in time, can win."""
        with self._lock:
            ride = self._rides[ride_id]
            now = time.monotonic()
            if (ride.state != "OFFERED" or ride.offer_id != offer_id
                    or ride.driver_id != driver_id or now >= ride.offer_expires_at):
                return False  # late / wrong-driver acceptance: 409 in the API
            ride.state, ride.offer_id = "ACCEPTED", ""
            ride.version += 1
            driver = self._drivers.get(driver_id)
            if driver is not None:
                driver.available = False
            return True

    def decline(self, ride_id, driver_id, offer_id):
        """Decline the live offer and immediately re-dispatch to the next driver."""
        with self._lock:
            ride = self._rides[ride_id]
            if ride.state != "OFFERED" or ride.offer_id != offer_id:
                return False
            ride.state, ride.driver_id, ride.offer_id = "REQUESTED", "", ""
            ride.offer_expires_at = 0.0
        self._offer_next(ride)
        return True

    def expire_offers(self):
        """Release timed-out offers and re-dispatch those rides; return ride ids."""
        expired = []
        with self._lock:
            now = time.monotonic()
            for ride in self._rides.values():
                if ride.state == "OFFERED" and now >= ride.offer_expires_at:
                    ride.state, ride.driver_id = "REQUESTED", ""
                    ride.offer_id, ride.offer_expires_at = "", 0.0
                    expired.append(ride)
        for ride in expired:
            self._offer_next(ride)
        return [ride.ride_id for ride in expired]

    def advance(self, ride_id, state):
        """Move an accepted ride through ARRIVING -> IN_PROGRESS -> COMPLETED."""
        allowed = {"ACCEPTED": {"ARRIVING", "CANCELLED"},
                   "ARRIVING": {"IN_PROGRESS", "CANCELLED"},
                   "IN_PROGRESS": {"COMPLETED", "CANCELLED"}}
        with self._lock:
            ride = self._rides[ride_id]
            if state not in allowed.get(ride.state, set()):
                raise ValueError(f"illegal transition {ride.state} -> {state}")
            ride.state = state
            ride.version += 1
            if state in ("COMPLETED", "CANCELLED"):
                driver = self._drivers.get(ride.driver_id)
                if driver is not None:
                    driver.available = True
            return ride

    def cancel(self, ride_id):
        """Cancel a ride that has not yet been accepted."""
        with self._lock:
            ride = self._rides[ride_id]
            if ride.state not in ("REQUESTED", "OFFERED"):
                raise ValueError(f"cannot cancel a {ride.state} ride")
            ride.state = "CANCELLED"
            return ride

    def ride(self, ride_id):
        """Return the ride record for the given id."""
        return self._rides[ride_id]

    # -- internals --------------------------------------------------------
    def _cell(self, lat, lon):
        """Return the spatial grid cell containing a (lat, lon) point."""
        return (int(lat // CELL_DEGREES), int(lon // CELL_DEGREES))

    def _offer_next(self, ride, radius_km=5.0):
        """Offer the ride to the nearest free driver, or mark it NO_DRIVER."""
        candidates = self.nearby_drivers(ride.pickup, radius_km)
        with self._lock:
            offered = {r.driver_id for r in self._rides.values()
                       if r.state == "OFFERED"}
            for _dist, driver in candidates:
                if driver.driver_id in offered or driver.driver_id in ride.tried:
                    continue
                ride.state = "OFFERED"
                ride.driver_id = driver.driver_id
                ride.tried.add(driver.driver_id)
                ride.offer_id = f"off_{ride.ride_id}_{driver.driver_id}"
                ride.offer_expires_at = time.monotonic() + self.offer_ttl_seconds
                ride.version += 1
                return ride
            ride.state = "NO_DRIVER"
            return ride
