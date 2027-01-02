"""Post-quantum companions for engine package manifests.

The engine store serves each build's signed ``manifest.json`` beside a
companion, ``manifest.json.mldsa``, signed under the ``publisher`` role of
the capability store's post-quantum policy. A companion binds the
manifest's canonical store name: the engine store's host followed by the
build's directory, which the store's one writer derives from the signed
claims (``<engine id>/<lane>/<platform>/<build identity>``), and
``/manifest.json``. Deriving the name from the claims rather than from the
address the bytes came from means a bundle carried to an air-gapped node
with its companion verifies exactly like the same manifest fetched from the
store.

The check runs after the classical signature has verified. What a failure
means follows the store's policy (`skulk.security.pq_publisher`).
"""

from collections.abc import Callable
from pathlib import Path
from typing import Final
from urllib.parse import urlsplit

from skulk.provisioning.engine_index import ENGINE_STORE_URL
from skulk.provisioning.engine_packages import (
    EnginePackageRefusedError,
    VerifiedEnginePackage,
)
from skulk.security.pq_companion import (
    COMPANION_SUFFIX,
    MAX_COMPANION_BYTES,
    PqCompanionError,
)
from skulk.security.pq_publisher import (
    PublisherDocumentChecker,
    check_publisher_companion,
)

ENGINE_MANIFEST_NAME: Final = "manifest.json"
"""Basename of a build's signed manifest in its store directory."""


def engine_manifest_name(package: VerifiedEnginePackage) -> str:
    """Return the canonical served name a manifest's companion binds.

    Args:
        package: A manifest whose classical signature verified.
    """
    claims = package.claims
    host = urlsplit(ENGINE_STORE_URL).hostname
    return (
        f"{host}/{claims.engine_id}/{claims.lane}/{claims.platform}/"
        f"{package.digest}/{ENGINE_MANIFEST_NAME}"
    )


def read_bundle_companion(bundle_path: Path) -> bytes | None:
    """Read the companion a local package bundle carries, or None without one.

    A link, a non-file or an oversized companion counts as absent: the
    store's policy judges a missing companion.
    """
    companion = bundle_path / (ENGINE_MANIFEST_NAME + COMPANION_SUFFIX)
    try:
        if companion.is_symlink() or not companion.is_file():
            return None
        if companion.stat().st_size > MAX_COMPANION_BYTES:
            return None
        return companion.read_bytes()
    except OSError:
        return None


def check_engine_manifest_companion(
    package: VerifiedEnginePackage,
    publisher: PublisherDocumentChecker | None,
    fetch_companion: Callable[[], bytes | None],
) -> None:
    """Check a verified manifest against its post-quantum companion.

    Args:
        package: A manifest whose classical signature verified.
        publisher: The engine trust client, which holds the store's policy;
            None skips the check.
        fetch_companion: Reads the companion, or returns None when it is
            absent or unreadable.

    Raises:
        EnginePackageRefusedError: ``signature_refused`` when the store
            requires post-quantum signatures and the manifest lacks a valid
            one, or no usable store policy is retained.
    """
    try:
        check_publisher_companion(
            publisher,
            engine_manifest_name(package),
            package.document,
            fetch_companion,
        )
    except PqCompanionError:
        raise EnginePackageRefusedError(
            "signature_refused",
            "the manifest lacks a valid post-quantum signature",
        ) from None
