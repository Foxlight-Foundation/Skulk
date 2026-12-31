"""The built-in capability store's publisher trust, anchored and renewed through TUF.

Skulk ships the store's TUF root beside this module. The store's repository
signs one target, the publisher trust the store vouches for: the publishers
it lists with their Ed25519 release keys, the publishers and artifacts it
revokes, a revision and an expiry. A host verifies that target from the
embedded root, replaying the root rotations it has already verified, and
keeps the last verified copy bound to its digest. A host that cannot reach the
store, or that runs offline, keeps reading with the trust it last verified
until that trust's own expiry.

The trust never wraps the catalog. The catalog and every release keep their
own publisher signatures, revision floors and expiry; this module only decides
which publishers the built-in source trusts for discovery.

A build without the embedded root has no built-in store: the client reports
itself unavailable and the host behaves as it did before the store existed.
"""

import base64
import contextlib
import hashlib
import re
import time
from pathlib import Path
from typing import Final, Literal, final

from filelock import FileLock

# python-tuf points root.json at the trusted root with a symbolic link, which an
# ordinary Windows account may not create. This subclass writes a copy there
# and is python-tuf's own client everywhere else.
from foxlight_model_preservation.tuf_client import TufUpdater as Updater
from pydantic import BaseModel, ConfigDict, Field
from tuf.ngclient.fetcher import FetcherInterface
from tuf.ngclient.urllib3_fetcher import Urllib3Fetcher

from skulk.extensions.runtime_artifacts import Digest, RuntimeTrust
from skulk.extensions.runtime_files import (
    private_directory,
    read_private,
    write_private,
)
from skulk.security.pq_companion import (
    MAX_COMPANION_BYTES,
    MAX_POLICY_BYTES,
    PqRoot,
    load_embedded_root,
)
from skulk.security.pq_feed import PqCheckResult, PqFeedGuard, PqRollbackError
from skulk.security.pq_tuf import (
    rollback_metadata_on_failure,
    verify_tuf_companions,
)

CAPABILITY_STORE_TRUST_URL: Final = "https://skulkapps.foxlight.ai/trust/"
"""TUF repository of the built-in store; metadata and targets live beneath it."""

CAPABILITY_STORE_CATALOG_URL: Final = "https://skulkapps.foxlight.ai/catalog/"
"""Directory the built-in store serves its signed catalog from."""

CAPABILITY_STORE_CATALOG_DOCUMENT: Final = "catalog.json"
"""Basename of the built-in store's signed catalog."""

CAPABILITY_STORE_EXTENDED_CATALOG_DOCUMENT: Final = "catalog-v3.json"
"""Separate signed catalog carrying expanded declarations; the old address stays readable."""
CAPABILITY_STORE_NATIVE_CATALOG_DOCUMENT: Final = "catalog-v4.json"
"""Native-aware catalog with full manifest and ABI consent identities."""

CAPABILITY_STORE_TRUST_TARGET: Final = "v1/publisher-trust.json"
"""The one TUF target the store signs: its publisher trust document."""

EMBEDDED_CAPABILITY_STORE_ROOT: Final = Path(__file__).with_name(
    "capability_store_root.json"
)
"""The store's TUF trust root, shipped as package data beside this module.

The plugin manager runs from a staged copy of the Skulk package, which copies
every file under the package, so the root travels with the manager. Absent,
the built-in store is inactive."""

_TRUST_TARGET_NAME: Final = re.compile(r"^v[0-9]+/[a-z0-9]+(?:-[a-z0-9]+)*\.json$")
"""Shape of a trust target path. The path is always chosen by host code."""

_CAPABILITY_RETAINED_NAME: Final = "last-known-good-trust.json"
"""Retained copy of the capability publisher trust; its name predates targets."""

_TRUST_BYTES: Final = 65536
"""Upper bound on the signed trust document; a real one is a few kilobytes."""

_ROOT_BYTES: Final = 512000
"""Upper bound on the embedded root, the updater's own root bound."""

_REFRESH_LOCK_SECONDS: Final = 20.0
"""How long a load waits for an earlier refresh still running in its thread."""


class StoreTrustUnavailableError(ValueError):
    """No verified, unexpired store trust is available to this host.

    Raised when the build ships no store root, or when neither a refresh nor
    the last verified copy yields trust that is still in force. Carries no
    address or document: callers name the refusal from a fixed vocabulary.
    """


def _retained_name(trust_target: str) -> str:
    """Name the retained copy of one trust target.

    The capability target keeps the name hosts already hold. Every other
    target gets a name derived from its own path, so two authorities can
    never read or overwrite each other's retained trust, even in one
    directory.
    """
    if trust_target == CAPABILITY_STORE_TRUST_TARGET:
        return _CAPABILITY_RETAINED_NAME
    return (
        f"last-known-good-{hashlib.sha256(trust_target.encode()).hexdigest()[:16]}.json"
    )


class _RetainedTrust(BaseModel):
    """The last store trust this host verified, bound to the bytes it verified."""

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")
    document: str = Field(
        max_length=_TRUST_BYTES,
        description="The trust target exactly as TUF verified it.",
    )
    sha256: Digest = Field(description="Digest of the verified document bytes.")
    revision: int = Field(ge=1, description="Trust revision the document carries.")
    verified_at: int = Field(gt=0, description="Unix time the document was verified.")


_RETAINED_POLICY_BYTES: Final = 4 * (MAX_POLICY_BYTES + MAX_COMPANION_BYTES) // 3 + 4096
"""Read bound for the retained policy: both documents base64-encoded, plus JSON."""


class _RetainedPqPolicy(BaseModel):
    """The store's last accepted post-quantum policy, verified again on every use."""

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")
    policy: str = Field(description="Base64 of the policy bytes as served.")
    companion: str = Field(description="Base64 of the policy companion as served.")


@final
class StoreTrustClient:
    """Verify, renew and retain the built-in store's publisher trust.

    The pattern is the model registry's: an explicit bootstrap from the
    embedded root (so a cached ``root.json`` is never trusted on its own),
    python-tuf replaying its verified ``root_history`` before the network,
    and a hash-bound last-known-good copy. The retained copy is also the
    store trust's revision floor: a verified target older than it, or a
    different document at its revision, is refused and the retained copy is
    kept.
    """

    def __init__(
        self,
        cache_dir: Path,
        *,
        embedded_root: Path = EMBEDDED_CAPABILITY_STORE_ROOT,
        base_url: str = CAPABILITY_STORE_TRUST_URL,
        catalog_url: str = CAPABILITY_STORE_CATALOG_URL,
        catalog_document: str = CAPABILITY_STORE_CATALOG_DOCUMENT,
        fetcher: FetcherInterface | None = None,
        socket_timeout_seconds: int = 4,
        trust_target: str = CAPABILITY_STORE_TRUST_TARGET,
        pq_root: PqRoot | Literal["embedded"] | None = "embedded",
    ) -> None:
        """Configure the store without touching the network or the disk.

        Args:
            cache_dir: Owner-only directory for TUF metadata, the downloaded
                target and the retained trust; created on first load.
            embedded_root: The store's TUF root shipped with this build.
            base_url: The store's TUF repository directory.
            catalog_url: Directory the store serves its signed catalog from.
            catalog_document: Basename of the store's signed catalog.
            fetcher: Network access for TUF, injectable for tests; defaults
                to python-tuf's urllib3 fetcher.
            socket_timeout_seconds: Connect and between-bytes timeout of the
                default fetcher.
            trust_target: The signed trust target this client reads, and the
                only one it ever returns. The default is the capability
                publisher trust. Another authority under the same root, such
                as engine packages, names its own target here from host
                code; it then has its own retained copy and its own revision
                floor, and never receives the capability publishers.
            pq_root: The store's offline post-quantum root. ``"embedded"``
                uses the root shipped with Skulk when ``base_url`` is the
                built-in store, and none for any other repository; ``None``
                skips post-quantum checks.

        Raises:
            ValueError: ``trust_target`` is not a versioned JSON target path.
        """
        if _TRUST_TARGET_NAME.fullmatch(trust_target) is None:
            raise ValueError("trust target must be a versioned JSON target path")
        self.cache_dir = cache_dir
        self.embedded_root = embedded_root
        self.base_url = base_url.rstrip("/") + "/"
        self.catalog_url = catalog_url
        self.catalog_document = catalog_document
        self.fetcher = fetcher
        self.socket_timeout_seconds = socket_timeout_seconds
        self.trust_target = trust_target
        self.retained_path = cache_dir / _retained_name(trust_target)
        self._pq_root_setting = pq_root
        self._pq_state_path = cache_dir / "pq" / "store-state.json"
        self._pq_policy_path = cache_dir / "pq" / "store-policy.json"
        self._pq_verified: set[tuple[int, str, str]] = set()

    @property
    def available(self) -> bool:
        """Whether this build ships the store's root, so the store can be used."""
        return self.embedded_root.is_file()

    def load(self, *, offline: bool, now: int | None = None) -> RuntimeTrust:
        """The newest verified store trust still in force.

        Online, the store's TUF repository is refreshed first; a newer
        verified trust replaces the retained copy. Any refresh failure (no
        network, an expired or unsigned role, a tampered target, a trust
        that is expired, older than the retained one or different at its
        revision) leaves the retained copy in place and it is used instead.
        Offline, the retained copy is used without network access.

        Args:
            offline: Use only the retained copy; never reach the network.
            now: Unix time for expiry checks; the current time by default.

        Returns:
            Verified publisher trust whose expiry is still ahead.

        Raises:
            StoreTrustUnavailableError: The build ships no store root, or no
                verified trust in force is available.

        Side effects:
            Writes TUF metadata, the downloaded target and the retained copy
            under ``cache_dir``.
        """
        current = now if now is not None else int(time.time())
        if not self.available:
            raise StoreTrustUnavailableError("this build ships no store root")
        try:
            private_directory(self.cache_dir)
            with FileLock(
                str(self.cache_dir / "refresh.lock"), timeout=_REFRESH_LOCK_SECONDS
            ):
                if not offline:
                    # Security fallback boundary: whatever the refresh refused,
                    # nothing it fetched was used. The retained copy decides,
                    # and its absence or expiry is the refusal.
                    with contextlib.suppress(Exception):
                        return self._refresh(current)
                return self._last_known_good(current)
        except (OSError, ValueError, TimeoutError) as error:
            raise StoreTrustUnavailableError(
                "no verified store trust in force"
            ) from error

    def last_known_good(self, *, now: int | None = None) -> RuntimeTrust:
        """The retained trust without any network access.

        Args:
            now: Unix time for the expiry check; the current time by default.

        Returns:
            The retained trust when it is intact and still in force.

        Raises:
            StoreTrustUnavailableError: Nothing is retained, the copy no
                longer matches its digest, or it has expired.
        """
        try:
            return self._last_known_good(now if now is not None else int(time.time()))
        except (OSError, ValueError) as error:
            raise StoreTrustUnavailableError(
                "no verified store trust in force"
            ) from error

    def _refresh(self, now: int) -> RuntimeTrust:
        """Refresh TUF metadata, then verify and retain the trust target."""
        metadata = self.cache_dir / "metadata"
        targets = self.cache_dir / "targets"
        private_directory(metadata)
        private_directory(targets)
        with self.embedded_root.open("rb") as source:
            root = source.read(_ROOT_BYTES + 1)
        if len(root) > _ROOT_BYTES:
            raise ValueError("embedded store root exceeds bound")
        fetcher = (
            self.fetcher
            if self.fetcher is not None
            else Urllib3Fetcher(
                socket_timeout=self.socket_timeout_seconds,
                app_user_agent="Skulk capability-store client",
            )
        )
        pq_root = self._pq_root()
        rollback = (
            rollback_metadata_on_failure(metadata)
            if pq_root is not None
            else contextlib.nullcontext()
        )
        # A refused post-quantum check puts the metadata back as it was, so
        # rejected metadata never becomes the next refresh's starting point.
        with rollback:
            updater = Updater(
                metadata_dir=str(metadata),
                metadata_base_url=f"{self.base_url}metadata/",
                target_dir=str(targets),
                target_base_url=f"{self.base_url}targets/",
                fetcher=fetcher,
                # An explicit bootstrap ignores an arbitrary cached root.json;
                # python-tuf then replays its verified local root_history before
                # consulting the network, so legitimate rotations persist.
                bootstrap=root,
            )
            updater.refresh()
            if pq_root is not None:
                # Under the refresh lock taken in load(), so the per-feed state
                # file is read and written by one check at a time.
                verify_tuf_companions(
                    fetcher,
                    root=pq_root,
                    state_path=self._pq_state_path,
                    metadata_dir=metadata,
                    repository_url=self.base_url,
                    verified=self._pq_verified,
                    # Retained as soon as it is accepted: its floor may already
                    # have moved past the previously retained policy.
                    on_policy_accepted=self._retain_pq_policy,
                )
        target = updater.get_targetinfo(self.trust_target)
        if target is None:
            raise ValueError("store repository signs no publisher trust")
        if target.length > _TRUST_BYTES:
            raise ValueError("store publisher trust exceeds bound")
        # download_target checks the signed length and hashes before the path
        # is returned, so a tampered target never reaches the parser.
        payload = Path(updater.download_target(target)).read_bytes()
        trust = RuntimeTrust.model_validate_json(payload)
        if now >= trust.expires_at:
            raise ValueError("store publisher trust has expired")
        digest = hashlib.sha256(payload).hexdigest()
        retained = self._retained_or_none()
        if retained is not None and (
            trust.revision < retained.revision
            or (trust.revision == retained.revision and digest != retained.sha256)
        ):
            raise ValueError("store publisher trust rollback refused")
        if retained is None or retained.sha256 != digest:
            write_private(
                self.retained_path,
                _RetainedTrust(
                    document=payload.decode("utf-8"),
                    sha256=digest,
                    revision=trust.revision,
                    verified_at=now,
                )
                .model_dump_json()
                .encode(),
            )
        return trust

    def check_publisher_document(
        self, name: str, document: bytes, companion: bytes | None
    ) -> PqCheckResult:
        """Check a store publisher's document against its post-quantum companion.

        Catalogs, runtime releases and engine documents are signed outside
        TUF, so their companions are checked under the `publisher` role of the
        store policy this client last accepted (retained at each refresh and
        verified again against the embedded root here).

        Args:
            name: The document's served name: host and path, for example
                ``skulkapps.foxlight.ai/catalog/catalog-v4.json``.
            document: The exact served bytes.
            companion: The served ``.mldsa`` companion, or None if absent.

        Returns:
            The check result; anything but ``verified`` is only reported while
            the store's policy is optional.

        Raises:
            PqRequiredError: The store requires post-quantum signatures and the
                document lacks a valid one, or no usable policy is retained.
        """
        guard = self._publisher_guard()
        if guard is None:
            return PqCheckResult(
                "no_policy", False, "no post-quantum root for this store"
            )
        return guard.check("publisher", name, document, companion)

    def needs_publisher_companion(self) -> bool:
        """Whether a publisher document's companion is worth fetching now.

        False when this store has no post-quantum root, or its retained policy
        assigns no publisher keys and is optional, so the check could only
        report the same thing again.

        Raises:
            PqRequiredError: The store requires post-quantum signatures and no
                usable policy is retained.
        """
        guard = self._publisher_guard()
        return guard is not None and guard.needs_companion("publisher")

    def _publisher_guard(self) -> PqFeedGuard | None:
        """A guard holding the retained store policy, or None without a root.

        Raises:
            PqRequiredError: The store requires post-quantum signatures and no
                usable policy is retained.
        """
        root = self._pq_root()
        if root is None:
            return None
        policy_bytes: bytes | None = None
        policy_companion: bytes | None = None
        try:
            retained = _RetainedPqPolicy.model_validate_json(
                read_private(self._pq_policy_path, _RETAINED_POLICY_BYTES)
            )
            policy_bytes = base64.b64decode(retained.policy, validate=True)
            policy_companion = base64.b64decode(retained.companion, validate=True)
        except (OSError, ValueError):
            pass
        guard = PqFeedGuard(root, self._pq_state_path)
        try:
            guard.accept_policy(policy_bytes, policy_companion)
        except PqRollbackError:
            # The retained policy is older than the state, from a crash between
            # writing the state and retaining the policy. Not an attack: treat
            # it as no usable policy until the next refresh retains it again.
            guard.accept_policy(None, None)
        return guard

    def _retain_pq_policy(self, policy: bytes, companion: bytes) -> None:
        """Keep the accepted policy for publisher documents checked between refreshes."""
        private_directory(self._pq_policy_path.parent)
        write_private(
            self._pq_policy_path,
            _RetainedPqPolicy(
                policy=base64.b64encode(policy).decode(),
                companion=base64.b64encode(companion).decode(),
            )
            .model_dump_json()
            .encode(),
        )

    def _pq_root(self) -> PqRoot | None:
        """The post-quantum root this client checks the store's metadata against."""
        setting = self._pq_root_setting
        if setting is None or isinstance(setting, PqRoot):
            return setting
        if self.base_url != CAPABILITY_STORE_TRUST_URL:
            return None
        return load_embedded_root("store")

    def _retained(self) -> _RetainedTrust:
        """The retained record, checked against its digest; raises when unusable."""
        record = _RetainedTrust.model_validate_json(
            read_private(self.retained_path, _TRUST_BYTES * 2 + 4096)
        )
        if hashlib.sha256(record.document.encode()).hexdigest() != record.sha256:
            raise ValueError("retained store trust differs from its digest")
        return record

    def _retained_or_none(self) -> _RetainedTrust | None:
        """The retained record, or ``None`` when absent or unusable.

        An unusable record is local damage, not a remote rollback: it must not
        stop the store from renewing, so a refresh treats it as first use.
        """
        try:
            return self._retained()
        except (OSError, ValueError):
            return None

    def _last_known_good(self, now: int) -> RuntimeTrust:
        """Read the retained trust and require it to still be in force."""
        record = self._retained()
        trust = RuntimeTrust.model_validate_json(record.document)
        if trust.revision != record.revision:
            raise ValueError("retained store trust revision differs")
        if now >= trust.expires_at:
            raise ValueError("retained store trust has expired")
        return trust
