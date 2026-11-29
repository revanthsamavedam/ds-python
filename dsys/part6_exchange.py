"""Part VI, Chapter 27 — Stock Exchange Matching Engine.

Translates Chapter 27 of "Distributed Systems from the Ground Up"
(Arpan Pathak, CC BY 4.0, 2026) into Python, standard library only.

The book's design: one symbol's limit order book is two priority
queues — bids highest price first, asks lowest price first — matched
by price-time priority (best price first, earliest sequence first at
equal price). Every trade executes at the passive resting order's
price. Before any order touches the book it passes pre-trade risk
checks (order-size cap, notional / credit limit, fat-finger price
collar, rate limit, firm kill switch). A single-threaded sequencer
assigns a monotonic seq id to every accepted command, and the
journal of sequenced commands is the audit trail.
"""

from collections import deque
from dataclasses import dataclass
import time

BUY = "BUY"
SELL = "SELL"


@dataclass
class Order:
    """One limit order resting in, or submitted to, the book."""
    order_id: int
    firm_id: str
    side: str            # "BUY" or "SELL"
    price_ticks: int      # integer ticks, e.g. 1005 = $10.05 at $0.01 tick
    qty: int
    seq: int = 0         # sequencer-assigned arrival order
    cl_ord_id: str = ""  # firm-supplied idempotency key
    tif: str = "DAY"     # "DAY" or "IOC"


@dataclass
class Trade:
    """One fill: quantity moved at the resting order's price."""
    price_ticks: int
    qty: int
    buy_order_id: int
    sell_order_id: int
    seq: int


@dataclass
class RiskLimits:
    """Pre-trade risk limits for one firm (book §27.2 control plane)."""
    max_order_qty: int = 100000
    max_notional_ticks: int = 5000000000
    price_collar_bps: int = 500  # 5% fat-finger collar vs reference price
    max_orders_per_sec: int = 10000
    kill_switch: bool = False


class OrderBook:
    """Price-time priority limit order book for one symbol."""

    def __init__(self, symbol="ACME"):
        self.symbol = symbol
        self.bids = {}   # price_ticks -> deque[Order], highest first
        self.asks = {}   # price_ticks -> deque[Order], lowest first
        self.orders = {}  # order_id -> Order (resting only)

    @property
    def best_bid(self):
        """Return the highest resting bid price, or None."""
        return max(self.bids) if self.bids else None

    @property
    def best_ask(self):
        """Return the lowest resting ask price, or None."""
        return min(self.asks) if self.asks else None

    def spread(self):
        """Return ask minus bid in ticks, or None if one side is empty."""
        if self.best_bid is None or self.best_ask is None:
            return None
        return self.best_ask - self.best_bid

    def _rest(self, order):
        """Append a partially filled order to its price level (FIFO tail)."""
        side = self.bids if order.side == BUY else self.asks
        side.setdefault(order.price_ticks, deque()).append(order)
        self.orders[order.order_id] = order

    def _take_best(self, side):
        """Pop the front order of the best price level on ``side``."""
        book = self.bids if side == BUY else self.asks
        price = max(book) if side == BUY else min(book)
        level = book[price]
        order = level[0]
        return price, level, order

    def submit(self, order):
        """Match ``order`` against the opposite side; rest the remainder.

        Returns the list of trades. Fills always trade at the passive
        resting order's price (price improvement for the aggressor).
        Self-trades are prevented: a resting order from the same firm
        is cancelled instead of executed against.
        """
        trades = []
        opposite = self.asks if order.side == BUY else self.bids
        cancelled_self = []
        while order.qty > 0 and opposite:
            best = min(opposite) if order.side == BUY else max(opposite)
            if order.side == BUY and order.price_ticks < best:
                break
            if order.side == SELL and order.price_ticks > best:
                break
            level = opposite[best]
            resting = level[0]
            if resting.firm_id == order.firm_id:
                # Self-trade prevention: cancel the resting order.
                level.popleft()
                del self.orders[resting.order_id]
                cancelled_self.append(resting.order_id)
                if not level:
                    del opposite[best]
                continue
            fill = min(order.qty, resting.qty)
            trades.append(Trade(
                price_ticks=best, qty=fill,
                buy_order_id=order.order_id if order.side == BUY
                else resting.order_id,
                sell_order_id=resting.order_id if order.side == BUY
                else order.order_id,
                seq=order.seq))
            order.qty -= fill
            resting.qty -= fill
            if resting.qty == 0:
                level.popleft()
                del self.orders[resting.order_id]
                if not level:
                    del opposite[best]
        if order.qty > 0 and order.tif != "IOC":
            self._rest(order)
        return trades, cancelled_self

    def cancel(self, order_id):
        """Cancel a resting order; return True if it was resting."""
        order = self.orders.pop(order_id, None)
        if order is None:
            return False
        book = self.bids if order.side == BUY else self.asks
        level = book[order.price_ticks]
        level.remove(order)
        if not level:
            del book[order.price_ticks]
        return True

    def reduce(self, order_id, new_qty):
        """Reduce a resting order's quantity in place (keeps priority)."""
        order = self.orders.get(order_id)
        if order is None or new_qty < 0 or new_qty >= order.qty:
            return False
        order.qty = new_qty
        return True

    def depth(self, side):
        """Return {price: total_qty} for one side of the book."""
        book = self.bids if side == BUY else self.asks
        return {p: sum(o.qty for o in level) for p, level in book.items()}


class Exchange:
    """Sequencer + pre-trade risk + matching core for one symbol."""

    def __init__(self, symbol="ACME"):
        self.book = OrderBook(symbol)
        self.symbol = symbol
        self.seq = 0
        self.journal = []       # sequenced commands (audit trail)
        self.trades = []        # all executed trades
        self.rejected = []      # (order, reason) for risk rejections
        self.limits = {}        # firm_id -> RiskLimits
        self.reference_price = None  # last trade / mid reference, ticks
        self._rate = {}         # firm_id -> (window_start, count)

    def set_limits(self, firm_id, limits):
        """Install pre-trade risk limits for one firm."""
        self.limits[firm_id] = limits

    def set_reference_price(self, price_ticks):
        """Set the reference price used by the fat-finger collar."""
        self.reference_price = price_ticks

    def halt_firm(self, firm_id):
        """Trip the kill switch for one firm (cancels nothing by itself)."""
        self.limits.setdefault(firm_id, RiskLimits()).kill_switch = True

    def _risk_check(self, order):
        """Return a rejection reason, or None if the order may proceed."""
        limits = self.limits.get(order.firm_id, RiskLimits())
        if limits.kill_switch:
            return "KILL_SWITCH"
        if order.qty <= 0 or order.qty > limits.max_order_qty:
            return "ORDER_TOO_LARGE"
        if order.price_ticks * order.qty > limits.max_notional_ticks:
            return "NOTIONAL_EXCEEDED"
        if self.reference_price:
            collar = self.reference_price * limits.price_collar_bps // 10000
            if (order.side == BUY
                    and order.price_ticks > self.reference_price + collar):
                return "PRICE_COLLAR"
            if (order.side == SELL
                    and order.price_ticks < self.reference_price - collar):
                return "PRICE_COLLAR"
        now = int(time.monotonic())
        window_start, count = self._rate.get(order.firm_id, (now, 0))
        if now != window_start:
            window_start, count = now, 0
        if count >= limits.max_orders_per_sec:
            return "RATE_LIMIT"
        self._rate[order.firm_id] = (window_start, count + 1)
        return None

    def submit_order(self, firm_id, side, price_ticks, qty, cl_ord_id="",
                     tif="DAY"):
        """Risk-check, sequence, and match one order.

        Returns a dict with status ("accepted"/"rejected"), the trades,
        the resting order id (if any), and the rejection reason.
        """
        # Idempotency: a resent cl_ord_id replays the first outcome.
        for entry in self.journal:
            if (entry.get("cl_ord_id") == cl_ord_id and cl_ord_id
                    and entry.get("type") == "order"):
                return {"status": "replayed", "seq": entry["seq"],
                        "trades": [], "order_id": entry["order_id"],
                        "reason": None}
        self.seq += 1
        order = Order(order_id=self.seq, firm_id=firm_id, side=side,
                      price_ticks=price_ticks, qty=qty, seq=self.seq,
                      cl_ord_id=cl_ord_id, tif=tif)
        reason = self._risk_check(order)
        if reason:
            self.rejected.append((order, reason))
            self.journal.append({"seq": self.seq, "type": "reject",
                                 "order_id": order.order_id,
                                 "cl_ord_id": cl_ord_id, "reason": reason})
            return {"status": "rejected", "seq": self.seq, "trades": [],
                    "order_id": order.order_id, "reason": reason}
        trades, cancelled_self = self.book.submit(order)
        for trade in trades:
            trade.seq = self.seq
            self.trades.append(trade)
            self.reference_price = trade.price_ticks
        self.journal.append({"seq": self.seq, "type": "order",
                             "order_id": order.order_id,
                             "cl_ord_id": cl_ord_id,
                             "side": side, "price_ticks": price_ticks,
                             "qty": qty})
        return {"status": "accepted", "seq": self.seq, "trades": trades,
                "order_id": order.order_id if order.qty > 0 or trades
                else order.order_id,
                "reason": None, "cancelled_self": cancelled_self}

    def cancel_order(self, order_id):
        """Cancel a resting order; returns True if it was resting."""
        self.seq += 1
        ok = self.book.cancel(order_id)
        self.journal.append({"seq": self.seq, "type": "cancel",
                             "order_id": order_id, "ok": ok})
        return ok

    def total_traded(self):
        """Return the total number of shares traded so far."""
        return sum(t.qty for t in self.trades)
