"""Chapter 14: URL Shortener.

Translates the book's design: disjoint counter range leasing plus a
bijective scramble before Base-62 encoding, custom aliases with
create-if-absent semantics, click counting kept off the redirect path,
expiry, and idempotent creation for the same long URL.

Stdlib only.
"""

import hashlib
import time

ALPHABET = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
BASE = 62
DOMAIN = BASE ** 7  # 3,521,614,606,208 codes, as in the book (section 14.4)
# A fixed odd multiplier coprime to DOMAIN gives a bijection on
# [0, DOMAIN): a small stand-in for the book's 4-round Feistel
# permutation, which also maps adjacent counters to unrelated codes.
_SCRAMBLE_MULT = 2654435761  # odd, coprime to 62**7
_SCRAMBLE_INV = pow(_SCRAMBLE_MULT, -1, DOMAIN)


def base62_encode(number):
    """Encode a non-negative integer as a Base-62 string."""
    if number < 0:
        raise ValueError("number must be non-negative")
    if number == 0:
        return "0"
    digits = []
    while number:
        number, rem = divmod(number, BASE)
        digits.append(ALPHABET[rem])
    return "".join(reversed(digits))


def base62_decode(code):
    """Decode a Base-62 string back to an integer."""
    value = 0
    for char in code:
        value = value * BASE + ALPHABET.index(char)
    return value


def scramble(counter):
    """Bijectively scramble a counter value inside [0, 62**7)."""
    return (counter * _SCRAMBLE_MULT) % DOMAIN


def unscramble(scrambled):
    """Invert :func:`scramble`."""
    return (scrambled * _SCRAMBLE_INV) % DOMAIN


def make_code(counter):
    """Turn a counter value into a 7-character short code."""
    return base62_encode(scramble(counter)).rjust(7, "0")


class LinkNotFound(KeyError):
    """Raised when a short code has no mapping."""


class LinkGone(LinkNotFound):
    """Raised when a short code is expired or quarantined (HTTP 410)."""


class AliasConflict(ValueError):
    """Raised when a requested custom alias already exists."""


class Shortener:
    """A URL shortener: counter allocation, aliases, clicks, expiry."""

    def __init__(self, clock=time.time):
        """Create an empty shortener; ``clock`` returns epoch seconds."""
        self._clock = clock
        self._counter = 0
        self._links = {}          # code -> dict(target, expires_at, blocked)
        self._clicks = {}         # code -> int
        self._by_url = {}         # (url, alias) -> code, for idempotent create
        self._idempotency = {}    # idempotency key -> code

    def create(self, url, alias=None, ttl_seconds=None, idempotency_key=None):
        """Shorten ``url``; return the short code (idempotent on retry)."""
        if not (url.startswith("http://") or url.startswith("https://")):
            raise ValueError("url must start with http:// or https://")
        if idempotency_key is not None and idempotency_key in self._idempotency:
            return self._idempotency[idempotency_key]
        if alias is not None:
            if alias in self._links:
                raise AliasConflict(f"alias {alias!r} already exists")
            code = alias
        else:
            key = (url, None)
            if key in self._by_url:
                code = self._by_url[key]
                if idempotency_key is not None:
                    self._idempotency[idempotency_key] = code
                return code
            self._counter += 1
            code = make_code(self._counter)
            self._by_url[key] = code
        expires_at = None
        if ttl_seconds is not None:
            expires_at = self._clock() + ttl_seconds
        self._links[code] = {"target": url, "expires_at": expires_at,
                             "blocked": False}
        self._clicks.setdefault(code, 0)
        if idempotency_key is not None:
            self._idempotency[idempotency_key] = code
        return code

    def resolve(self, code):
        """Return the target URL for ``code`` (raises if unknown/expired)."""
        link = self._links.get(code)
        if link is None:
            raise LinkNotFound(code)
        if link["blocked"]:
            raise LinkGone(code)
        if link["expires_at"] is not None and self._clock() > link["expires_at"]:
            raise LinkGone(code)
        return link["target"]

    def click(self, code):
        """Record one click (async analytics in the book) and redirect."""
        url = self.resolve(code)
        self._clicks[code] += 1
        return url

    def click_count(self, code):
        """Return the total clicks recorded for ``code``."""
        return self._clicks.get(code, 0)

    def block(self, code):
        """Quarantine ``code`` so it resolves as gone (HTTP 410)."""
        if code not in self._links:
            raise LinkNotFound(code)
        self._links[code]["blocked"] = True
