"""Hybrid post-quantum key exchange for Skulk's Python TLS listeners.

The phone link's inner TLS (the relay-only gateway listener) carries chats and
bearer tokens, so it is the largest record-now-decrypt-later exposure. TLS 1.3
with the hybrid group X25519MLKEM768 keeps recorded traffic confidential as
long as either X25519 or ML-KEM-768 holds.

How a listener gets there depends on the interpreter:

- Python releases with ``SSLContext.set_groups`` (added after 3.13) are given
  an explicit list, hybrid first, then the classical groups every TLS 1.3
  client supports. Groups the TLS library does not know are skipped (the
  ``?`` prefix), so the list never makes a context unusable.
- Python 3.13, which Skulk ships, has no way to choose groups. OpenSSL 3.5
  and later already offer X25519MLKEM768 first by default, and a server picks
  from its own first preference group the client supports, so a hybrid
  client gets hybrid and a classical client falls back to X25519 or P-256.
- Anything older offers classical key exchange only. The listener still
  works, a warning is logged once, and ``skulk doctor`` reports it.

Either way a classical peer keeps working: nothing here removes a group.
"""

import ssl
from collections.abc import Callable
from functools import cache
from typing import Final, Literal, cast

from loguru import logger

HYBRID_GROUP: Final = "X25519MLKEM768"
"""The hybrid group this module prefers: ML-KEM-768 with X25519 (RFC 10024)."""

PREFERRED_GROUPS: Final = (
    "?X25519MLKEM768:X25519:secp256r1:?X448:secp384r1:secp521r1:?ffdhe2048:?ffdhe3072"
)
"""Server preference order: hybrid first, then OpenSSL's classical defaults."""

HYBRID_OPENSSL: Final = (3, 5)
"""First OpenSSL release whose default TLS 1.3 groups put X25519MLKEM768 first."""

KeyExchange = Literal["explicit", "library_default", "classical_only"]
"""How a context offers key exchange after `prefer_hybrid_key_exchange`.

``explicit``: the hybrid-first list was set on the context. ``library_default``:
the TLS library's own defaults already prefer the hybrid group.
``classical_only``: the library offers no hybrid group by default.
"""


def offers_hybrid_by_default(
    library: str | None = None, version: tuple[int, ...] | None = None
) -> bool:
    """Whether a TLS library's default groups put X25519MLKEM768 first.

    Args:
        library: The library name, ``ssl.OPENSSL_VERSION`` by default.
        version: Its version numbers, ``ssl.OPENSSL_VERSION_INFO`` by default.
    """
    name = library if library is not None else ssl.OPENSSL_VERSION
    numbers = version if version is not None else tuple(ssl.OPENSSL_VERSION_INFO[:3])
    return name.startswith("OpenSSL") and numbers[:2] >= HYBRID_OPENSSL


def prefer_hybrid_key_exchange(
    context: ssl.SSLContext, *, purpose: str = "the phone link's inner TLS"
) -> KeyExchange:
    """Make ``context`` prefer hybrid key exchange, keeping classical fallback.

    Args:
        context: A TLS context about to serve connections.
        purpose: What the context protects, for the warning a classical-only
            library logs.

    Returns:
        How the context offers key exchange afterwards.
    """
    set_groups = cast(
        Callable[[str], None] | None, getattr(context, "set_groups", None)
    )
    if set_groups is not None:
        try:
            set_groups(PREFERRED_GROUPS)
        except (ssl.SSLError, ValueError) as error:
            # A library that refuses the list keeps its defaults, which are
            # judged below like any other library's.
            logger.debug(f"TLS group preference not applied: {error}")
        else:
            return "explicit"
    if offers_hybrid_by_default():
        return "library_default"
    _warn_classical_only(purpose, ssl.OPENSSL_VERSION)
    return "classical_only"


@cache
def _warn_classical_only(purpose: str, library: str) -> None:
    """Log once per purpose and library that key exchange is classical only."""
    logger.warning(
        f"{purpose} uses classical key exchange only: {library} does not offer "
        f"{HYBRID_GROUP}; see `skulk doctor` (post-quantum-tls)"
    )
