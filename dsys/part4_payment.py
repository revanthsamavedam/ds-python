"""Payment system -- Chapter 19 of "Distributed Systems from the Ground Up".

Translates the book's idempotent payment platform to stdlib-only Python:
caller-supplied idempotency keys (safe retry of indeterminate writes),
an immutable double-entry ledger (every transfer is a balanced
debit+credit pair, so the ledger always sums to zero), and strict
payment states (pending / succeeded / failed). No third-party deps.
"""

import hashlib
import itertools
import json
import threading
from dataclasses import dataclass, field


@dataclass(frozen=True)
class LedgerEntry:
    """One immutable signed minor-unit movement in the ledger."""
    tx_id: str
    account: str
    currency: str
    delta_minor: int


@dataclass
class Payment:
    """A single payment and its lifecycle state."""
    payment_id: str
    payer: str
    merchant: str
    amount_minor: int
    currency: str
    fee_minor: int = 0
    state: str = "pending"  # pending | succeeded | failed | partially_refunded | refunded
    refunded_minor: int = 0


class IdempotencyConflict(ValueError):
    """Raised when an idempotency key is reused with a different payload."""


class PaymentSystem:
    """Idempotent charges over an append-only double-entry ledger."""

    FEE_ACCOUNT = "platform_fee"

    def __init__(self, opening_balances=None):
        """Create a payment system, optionally seeding account balances."""
        self._lock = threading.Lock()
        self._ledger = []            # list[LedgerEntry], append-only
        self._payments = {}          # payment_id -> Payment
        self._idem = {}              # key -> (payload_hash, payment_id, result)
        self._counter = itertools.count(1)
        self._opening = dict(opening_balances or {})

    # -- public API -----------------------------------------------------
    def charge(self, idempotency_key, payer, merchant, amount_minor,
               currency="EUR", fee_minor=0):
        """Charge payer once; a retry with the same key returns the original result."""
        payload = {"payer": payer, "merchant": merchant,
                   "amount_minor": amount_minor, "currency": currency,
                   "fee_minor": fee_minor}
        digest = hashlib.sha256(
            json.dumps(payload, sort_keys=True).encode()).hexdigest()
        with self._lock:
            if idempotency_key in self._idem:
                old_digest, _pid, result = self._idem[idempotency_key]
                if old_digest != digest:
                    raise IdempotencyConflict(
                        "idempotency key reused with a different payload")
                return result  # replay: zero duplicate side effects
            pid = f"pay_{next(self._counter):04d}"
            payment = Payment(pid, payer, merchant, amount_minor,
                              currency, fee_minor)
            self._payments[pid] = payment
            if amount_minor <= 0 or fee_minor < 0 or fee_minor >= amount_minor:
                payment.state = "failed"
                result = {"payment_id": pid, "state": "failed",
                          "amount_minor": amount_minor, "currency": currency}
                self._idem[idempotency_key] = (digest, pid, result)
                return result
            if self.balance(payer) < amount_minor:
                # Declines are cached under the key exactly like successes.
                payment.state = "failed"
                result = {"payment_id": pid, "state": "failed",
                          "amount_minor": amount_minor, "currency": currency}
                self._idem[idempotency_key] = (digest, pid, result)
                return result
            # Balanced double-entry: debit payer, credit merchant + fee.
            self._append(pid, payer, currency, -amount_minor)
            self._append(pid, merchant, currency, amount_minor - fee_minor)
            if fee_minor:
                self._append(pid, self.FEE_ACCOUNT, currency, fee_minor)
            payment.state = "succeeded"
            result = {"payment_id": pid, "state": "succeeded",
                      "amount_minor": amount_minor, "currency": currency}
            self._idem[idempotency_key] = (digest, pid, result)
            return result

    def refund(self, payment_id, amount_minor):
        """Refund part or all of a succeeded payment via reversing entries."""
        with self._lock:
            payment = self._payments[payment_id]
            if payment.state not in ("succeeded", "partially_refunded"):
                raise ValueError(f"cannot refund a {payment.state} payment")
            if amount_minor <= 0 or \
                    payment.refunded_minor + amount_minor > payment.amount_minor:
                raise ValueError("refund exceeds captured amount")
            tx_id = f"{payment_id}-refund-{payment.refunded_minor + amount_minor}"
            # Reverse the original split proportionally: fee share first.
            fee_part = min(payment.fee_minor, amount_minor)
            merchant_part = amount_minor - fee_part
            self._append(tx_id, payment.payer, payment.currency, amount_minor)
            self._append(tx_id, payment.merchant, payment.currency, -merchant_part)
            if fee_part:
                self._append(tx_id, self.FEE_ACCOUNT, payment.currency, -fee_part)
            payment.refunded_minor += amount_minor
            payment.state = ("refunded" if payment.refunded_minor == payment.amount_minor
                             else "partially_refunded")
            return {"payment_id": payment_id, "state": payment.state,
                    "refunded_minor": payment.refunded_minor}

    def balance(self, account):
        """Return an account's balance: opening balance plus its ledger entries."""
        total = self._opening.get(account, 0)
        return total + sum(e.delta_minor for e in self._ledger
                           if e.account == account)

    def ledger_total(self):
        """Return the sum of every ledger entry; must always be zero."""
        return sum(e.delta_minor for e in self._ledger)

    def ledger(self):
        """Return a copy of the append-only ledger entries."""
        return list(self._ledger)

    def payment(self, payment_id):
        """Return the payment record for the given id."""
        return self._payments[payment_id]

    # -- internals ------------------------------------------------------
    def _append(self, tx_id, account, currency, delta_minor):
        """Append one immutable ledger entry (never update or delete)."""
        assert delta_minor != 0
        self._ledger.append(LedgerEntry(tx_id, account, currency, delta_minor))
