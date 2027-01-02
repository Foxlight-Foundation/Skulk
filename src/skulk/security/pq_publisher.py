"""Post-quantum companions for documents a store publisher signs outside TUF.

The capability store's TUF metadata is checked in `skulk.security.pq_tuf`.
Several documents are signed by publishers the store vouches for instead:
the store catalog, managed-plugin runtime releases, the engine package index
and each engine package manifest. Each such document gets a companion served
at the document's own URL plus `.mldsa`, named by the document's host and
path (for example `engines.foxlight.ai/index-v1.json`). Companions are
checked under the `publisher` role of the store's signed policy, which the
store's trust client retains at each refresh.

The store's trust client (`StoreTrustClient`) is the one implementation of
`PublisherDocumentChecker`; readers take the protocol so they can be tested
without a TUF repository.

What a failed check means follows the store's policy exactly as for TUF
metadata: while the policy is optional a missing or invalid companion is
logged and the classical signature alone decides; once the store requires
post-quantum signatures the document is refused like one with a bad
classical signature.
"""

from collections.abc import Callable
from typing import Protocol
from urllib.parse import urlsplit

from skulk.security.pq_feed import PqCheckResult


class PublisherDocumentChecker(Protocol):
    """Checks a publisher document's companion under the store's policy."""

    def needs_publisher_companion(self) -> bool:
        """Whether fetching the companion can change the outcome.

        Raises:
            PqRequiredError: The store requires post-quantum signatures and no
                usable policy is retained.
        """
        ...

    def check_publisher_document(
        self, name: str, document: bytes, companion: bytes | None
    ) -> PqCheckResult:
        """Check one document's companion and enforce the store's policy.

        Raises:
            PqRequiredError: The store requires post-quantum signatures and
                the document lacks a valid one.
        """
        ...


def publisher_document_name(url: str) -> str:
    """Return the name a publisher document's companion binds: host and path.

    Args:
        url: The HTTPS address the document is served at.

    Raises:
        ValueError: The address has no host.
    """
    parsed = urlsplit(url)
    if not parsed.hostname:
        raise ValueError("a publisher document address needs a host")
    return f"{parsed.hostname}{parsed.path}"


def check_publisher_companion(
    checker: PublisherDocumentChecker | None,
    name: str,
    document: bytes,
    fetch_companion: Callable[[], bytes | None],
) -> PqCheckResult | None:
    """Check one publisher document, fetching its companion only when it matters.

    Args:
        checker: The store's checker, or None when the document comes from a
            source the store does not govern (no post-quantum check applies).
        name: The served name the companion must bind (host and path).
        document: The exact bytes whose classical signature already verified.
        fetch_companion: Reads the companion; returns None when it is absent
            or unreadable, which the policy judges like any missing companion.

    Returns:
        The check result, or None when no check applied.

    Raises:
        PqRequiredError: The store requires post-quantum signatures and the
            document lacks a valid one, or no usable policy is retained.
    """
    if checker is None or not checker.needs_publisher_companion():
        return None
    return checker.check_publisher_document(name, document, fetch_companion())
