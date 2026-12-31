"""The built-in capability store: trust anchored in an embedded TUF root, renewed by itself."""

import importlib.machinery
import importlib.util
import json
import sys
import sysconfig
import time
from pathlib import Path

import httpx
import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from pydantic import JsonValue, SecretStr, TypeAdapter
from tuf.api.metadata import (
    Metadata,
    Root,  # pyright: ignore[reportPrivateImportUsage]
)

from skulk.extensions import service_snapshot
from skulk.extensions.capability_store import (
    CAPABILITY_STORE_CATALOG_DOCUMENT,
    CAPABILITY_STORE_CATALOG_URL,
    CAPABILITY_STORE_EXTENDED_CATALOG_DOCUMENT,
    CAPABILITY_STORE_NATIVE_CATALOG_DOCUMENT,
    EMBEDDED_CAPABILITY_STORE_ROOT,
    StoreTrustClient,
    StoreTrustUnavailableError,
)
from skulk.extensions.runtime_artifacts import RuntimeTrust, canonical_json
from skulk.extensions.runtime_catalog import (
    CatalogRefusal,
    CatalogRefusedError,
    CatalogSourceUpdate,
    HostCatalog,
)
from skulk.extensions.runtime_files import private_directory
from skulk.extensions.tests.store_repository import StoreRepository, trust_document
from skulk.security.tests import pq_fixtures

STORE_CATALOG = CAPABILITY_STORE_CATALOG_URL + CAPABILITY_STORE_CATALOG_DOCUMENT


def _catalog(
    key: Ed25519PrivateKey, *, revision: int = 1, publisher: str = "fixture"
) -> bytes:
    """A protocol 2 catalog listing one release, valid for a month."""
    now = int(time.time())
    catalog: dict[str, JsonValue] = {
        "protocol": 2,
        "publisher": publisher,
        "revision": revision,
        "created_at": now - 1,
        "expires_at": now + 30 * 86400,
        "entries": [
            {
                "bundle_id": "example.studio",
                "bundle_version": "1.0.0",
                "title": "Example Studio",
                "publisher": publisher,
                "sequence": 1,
                "feed_url": "https://skulkapps.foxlight.ai/releases/example/1/",
                "release_sha256": "1" * 64,
                "release_digest": "2" * 64,
                "artifact_sha256": "3" * 64,
                "artifact_size": 4096,
                "transfer_bytes": 4096,
                "platforms": ["darwin", "linux"],
                "skulk_build_sha256": "a" * 64,
                "skulk_requires": ">=2.0.1,<3",
                "permissions": ["local synthetic operation"],
                "descriptors": ["example.render@1.0.0"],
                "expires_at": now + 30 * 86400,
            }
        ],
    }
    signature = key.sign(canonical_json(catalog)).hex()
    return json.dumps({"catalog": catalog, "signature": signature}).encode()


class _Store:
    """One host on the store: its repository, client, catalog and served documents."""

    def __init__(self, root: Path) -> None:
        self.repository = StoreRepository()
        self.publisher = Ed25519PrivateKey.generate()
        manager = root / "manager"
        private_directory(manager)
        embedded = root / "capability_store_root.json"
        embedded.write_bytes(self.repository.embedded_root)
        self.client = StoreTrustClient(
            manager / "store-trust",
            embedded_root=embedded,
            fetcher=self.repository.fetcher,
        )
        self.original = _catalog(self.publisher)
        self.served = [self.original]
        self.catalog_requests: list[httpx.Request] = []
        self.catalog = HostCatalog(
            manager, transport=httpx.MockTransport(self.respond), store=self.client
        )

    def respond(self, request: httpx.Request) -> httpx.Response:
        self.catalog_requests.append(request)
        if str(request.url) == STORE_CATALOG or request.url.host == (
            "private.example.test"
        ):
            return httpx.Response(200, content=self.served[0])
        return httpx.Response(404)

    def publish(
        self,
        revision: int,
        *,
        expires_in: int = 86400,
        revoked_publishers: tuple[str, ...] = (),
        revoked_artifacts: tuple[str, ...] = (),
    ) -> None:
        """Sign a trust revision naming this store's publisher key."""
        self.repository.publish_trust(
            trust_document(
                self.publisher,
                revision=revision,
                expires_in=expires_in,
                revoked_publishers=revoked_publishers,
                revoked_artifacts=revoked_artifacts,
            )
        )

    def trust_revision(self) -> int | None:
        return self.catalog.source_status().trust_revision

    async def refused(
        self, *, now: int | None = None, offline: bool = False
    ) -> CatalogRefusal:
        with pytest.raises(CatalogRefusedError) as refused:
            await self.catalog.fetch(now=now, offline=offline)
        return refused.value.code


async def test_first_use_lists_the_store_with_nothing_to_configure(
    tmp_path: Path,
) -> None:
    """A fresh host reads the store from the embedded root, anonymously."""
    store = _Store(tmp_path)
    status = store.catalog.source_status()
    assert status.builtin_store and status.builtin_store_available
    assert status.configured and status.credential_ready
    assert (status.revision, status.trust_revision) == (0, None)
    store.publish(1)
    verified = await store.catalog.fetch()
    assert verified.claims.publisher == "fixture"
    assert [entry.bundle_id for entry in verified.entries] == ["example.studio"]
    assert [str(request.url) for request in store.catalog_requests] == [
        CAPABILITY_STORE_CATALOG_URL + CAPABILITY_STORE_NATIVE_CATALOG_DOCUMENT,
        CAPABILITY_STORE_CATALOG_URL + CAPABILITY_STORE_EXTENDED_CATALOG_DOCUMENT,
        STORE_CATALOG,
    ]
    assert "authorization" not in store.catalog_requests[0].headers
    status = store.catalog.source_status()
    assert status.builtin_store and status.configured
    assert (status.revision, status.trust_revision) == (1, 1)
    assert store.catalog.trust().publishers == {
        "fixture": store.publisher.public_key().public_bytes_raw().hex()
    }
    # Every existing floor applies to the seeded source unchanged.
    store.served[0] = _catalog(store.publisher, revision=2)
    assert (await store.catalog.fetch()).claims.revision == 2
    store.served[0] = store.original
    assert await store.refused() == "catalog_rollback_refused"


async def test_a_renewed_trust_is_applied_and_an_older_one_never(
    tmp_path: Path,
) -> None:
    """The store renews trust by itself; a rollback through a valid TUF update is refused."""
    store = _Store(tmp_path)
    store.publish(1)
    await store.catalog.fetch()
    second = Ed25519PrivateKey.generate()
    store.repository.publish_trust(
        RuntimeTrust(
            revision=2,
            expires_at=int(time.time()) + 7 * 86400,
            publishers={
                "fixture": store.publisher.public_key().public_bytes_raw().hex(),
                "second": second.public_key().public_bytes_raw().hex(),
            },
        )
        .model_dump_json()
        .encode()
    )
    await store.catalog.fetch()
    assert store.trust_revision() == 2
    assert set(store.catalog.trust().publishers) == {"fixture", "second"}
    # A renewed timestamp alone changes nothing and is accepted.
    store.repository.renew_timestamp()
    await store.catalog.fetch()
    assert store.trust_revision() == 2
    # An older revision, signed under a newer targets version, is refused;
    # so is a different document at the revision already held.
    store.publish(1)
    await store.catalog.fetch()
    assert store.trust_revision() == 2
    store.publish(2, expires_in=3 * 86400)
    await store.catalog.fetch()
    assert store.trust_revision() == 2
    assert set(store.catalog.trust().publishers) == {"fixture", "second"}
    assert store.client.last_known_good().revision == 2
    store.publish(3)
    await store.catalog.fetch()
    assert store.trust_revision() == 3
    assert set(store.catalog.trust().publishers) == {"fixture"}


async def test_a_key_rotation_through_a_new_root_is_accepted(tmp_path: Path) -> None:
    """A new root version replaces root and targets keys; hosts follow it unaided."""
    store = _Store(tmp_path)
    repository = store.repository
    store.publish(1)
    await store.catalog.fetch()
    retired = repository.targets_signer
    repository.rotate_keys()
    current = repository.targets_signer
    store.publish(2)
    await store.catalog.fetch()
    assert store.trust_revision() == 2
    # The verified rotation is replayed from the host's own root history, so
    # the store need not keep serving it.
    rotated_url = repository.base_url + "metadata/2.root.json"
    rotated = repository.files.pop(rotated_url)
    store.publish(3)
    await store.catalog.fetch()
    assert store.trust_revision() == 3
    # The retired targets key no longer signs anything this host accepts.
    repository.targets_signer = retired
    store.publish(4)
    await store.catalog.fetch()
    assert store.trust_revision() == 3
    # A host that first starts after the rotation follows it from the root
    # its build shipped.
    repository.files[rotated_url] = rotated
    repository.targets_signer = current
    store.publish(5)
    fresh = StoreTrustClient(
        tmp_path / "fresh",
        embedded_root=store.client.embedded_root,
        fetcher=repository.fetcher,
    )
    assert fresh.load(offline=False).revision == 5


async def test_an_expired_trust_is_refused(tmp_path: Path) -> None:
    """Expired trust is never applied, and held trust that lapses must be renewed."""
    store = _Store(tmp_path)
    store.publish(1, expires_in=-60)
    assert await store.refused() == "catalog_store_trust_unavailable"
    assert store.trust_revision() is None
    store.publish(2, expires_in=3600)
    await store.catalog.fetch()
    assert store.trust_revision() == 2
    store.publish(3, expires_in=-60)
    await store.catalog.fetch()
    assert store.trust_revision() == 2
    # Two hours on, the held trust has lapsed. Without the store the host
    # refuses by name; once the store signs current trust, it is applied.
    later = int(time.time()) + 7200
    store.repository.fetcher.reachable = False
    assert await store.refused(now=later) == "catalog_store_trust_unavailable"
    store.repository.fetcher.reachable = True
    store.publish(4)
    await store.catalog.fetch(now=later)
    assert store.trust_revision() == 4


async def test_the_stores_current_revocations_are_what_applies(
    tmp_path: Path,
) -> None:
    """A revocation applies at once; a later document that drops it restores nothing held."""
    store = _Store(tmp_path)
    store.publish(1)
    await store.catalog.fetch()
    store.publish(2, revoked_artifacts=("2" * 64,))
    assert (await store.catalog.fetch()).entries == ()
    store.publish(3, revoked_publishers=("fixture",))
    assert await store.refused() == "catalog_trust_refused"
    # The store withdrew a mistaken revocation: its current document is the
    # whole truth, so the publisher and the artifact are offered again.
    store.publish(4)
    assert [entry.sequence for entry in (await store.catalog.fetch()).entries] == [1]
    trust = store.catalog.trust()
    assert trust.revision == 4
    assert (trust.revoked_publishers, trust.revoked_artifacts) == ((), ())


async def test_store_revocations_past_the_trust_bounds_never_accumulate(
    tmp_path: Path,
) -> None:
    """Two revisions whose revocations together exceed a bound still renew cleanly."""
    store = _Store(tmp_path)
    first = tuple(f"{index:064x}" for index in range(100))
    second = tuple(f"{index:064x}" for index in range(100, 140))
    store.publish(1, revoked_artifacts=first)
    await store.catalog.fetch()
    assert len(store.catalog.trust().revoked_artifacts) == 100
    store.publish(2, revoked_artifacts=second)
    await store.catalog.fetch()
    trust = store.catalog.trust()
    assert trust.revision == 2
    assert trust.revoked_artifacts == second


async def test_revocations_never_cross_between_the_store_and_a_private_catalog(
    tmp_path: Path,
) -> None:
    """A publisher name means nothing across sources; neither side's revocations follow."""
    store = _Store(tmp_path)
    store.publish(1, revoked_publishers=("fixture",))
    assert await store.refused() == "catalog_trust_refused"
    private_key = Ed25519PrivateKey.generate()
    private_public = private_key.public_key().public_bytes_raw().hex()
    # The store revoked "fixture"; a private catalog's own "fixture" is not.
    await store.catalog.configure(
        CatalogSourceUpdate(
            expected_revision=1,
            base_url="https://private.example.test/",
            trust=RuntimeTrust(
                revision=2,
                expires_at=int(time.time()) + 3600,
                publishers={"fixture": private_public},
            ),
        )
    )
    assert store.catalog.trust().revoked_publishers == ()
    store.served[0] = _catalog(private_key)
    assert (await store.catalog.fetch()).claims.publisher == "fixture"
    # Within the private catalog's own history revocations still carry.
    await store.catalog.configure(
        CatalogSourceUpdate(
            expected_revision=2,
            trust=RuntimeTrust(
                revision=3,
                expires_at=int(time.time()) + 3600,
                publishers={"fixture": private_public},
                revoked_publishers=("fixture",),
            ),
        )
    )
    await store.catalog.configure(
        CatalogSourceUpdate(
            expected_revision=3,
            trust=RuntimeTrust(
                revision=4,
                expires_at=int(time.time()) + 3600,
                publishers={"fixture": private_public},
            ),
        )
    )
    assert store.catalog.trust().revoked_publishers == ("fixture",)
    # The private revocation of "fixture" does not follow the host back to
    # the store, whose current document no longer revokes it.
    store.publish(2)
    status = await store.catalog.use_builtin_store(4)
    assert status.builtin_store and status.trust_revision == 2
    assert store.catalog.trust().revoked_publishers == ()
    store.served[0] = _catalog(store.publisher)
    assert (await store.catalog.fetch()).claims.publisher == "fixture"


async def test_offline_uses_the_last_verified_trust(tmp_path: Path) -> None:
    """Offline, nothing reaches the store's repository; the retained copy serves."""
    store = _Store(tmp_path)
    store.publish(1)
    assert await store.refused(offline=True) == "catalog_store_trust_unavailable"
    assert store.repository.fetcher.requests == []
    await store.catalog.fetch()
    store.publish(2)
    requests = len(store.repository.fetcher.requests)
    await store.catalog.fetch(offline=True)
    assert store.repository.fetcher.requests[requests:] == []
    assert store.trust_revision() == 1
    assert store.client.load(offline=True).revision == 1
    # An unreachable store reads the same as offline: the held trust serves.
    store.repository.fetcher.reachable = False
    await store.catalog.fetch()
    assert store.trust_revision() == 1
    store.repository.fetcher.reachable = True
    await store.catalog.fetch()
    assert store.trust_revision() == 2


async def test_a_tampered_target_is_refused(tmp_path: Path) -> None:
    """Bytes that differ from the signed target are never parsed or retained."""
    store = _Store(tmp_path)
    forged = trust_document(Ed25519PrivateKey.generate(), revision=9)
    store.repository.publish_trust(
        trust_document(store.publisher, revision=1), served=forged
    )
    assert await store.refused() == "catalog_store_trust_unavailable"
    store.publish(1)
    await store.catalog.fetch()
    store.repository.publish_trust(
        trust_document(store.publisher, revision=2), served=forged
    )
    await store.catalog.fetch()
    assert store.trust_revision() == 1
    assert store.client.last_known_good().revision == 1
    # A retained copy edited on disk no longer matches its digest.
    record = TypeAdapter(dict[str, JsonValue])
    retained = record.validate_json(store.client.retained_path.read_bytes())
    retained["document"] = forged.decode()
    store.client.retained_path.write_bytes(record.dump_json(retained))
    with pytest.raises(StoreTrustUnavailableError):
        store.client.last_known_good()


async def test_a_private_catalog_replaces_the_store_and_the_owner_switches_back(
    tmp_path: Path,
) -> None:
    """One source at a time: the store by default, a private catalog on request."""
    store = _Store(tmp_path)
    store.publish(1)
    await store.catalog.fetch()
    private_key = Ed25519PrivateKey.generate()
    private_trust = RuntimeTrust(
        revision=5,
        expires_at=int(time.time()) + 3600,
        publishers={"fixture": private_key.public_key().public_bytes_raw().hex()},
    )

    async def configure_refused(update: CatalogSourceUpdate) -> CatalogRefusal:
        with pytest.raises(CatalogRefusedError) as refused:
            await store.catalog.configure(update)
        return refused.value.code

    # Leaving the store is a first setup: an address and trust of its own.
    assert (
        await configure_refused(
            CatalogSourceUpdate(expected_revision=1, trust=private_trust)
        )
        == "catalog_setup_incomplete"
    )
    assert (
        await configure_refused(
            CatalogSourceUpdate(
                expected_revision=1, base_url="https://private.example.test/"
            )
        )
        == "catalog_setup_incomplete"
    )
    # The store's own address is not a private catalog.
    assert (
        await configure_refused(
            CatalogSourceUpdate(
                expected_revision=1,
                base_url=CAPABILITY_STORE_CATALOG_URL,
                trust=private_trust,
            )
        )
        == "catalog_source_reserved"
    )
    status = await store.catalog.configure(
        CatalogSourceUpdate(
            expected_revision=1,
            base_url="https://private.example.test/",
            trust=private_trust,
            token=SecretStr("private-catalog-token"),
        )
    )
    assert not status.builtin_store and status.builtin_store_available
    assert (status.revision, status.trust_revision) == (2, 5)
    store.served[0] = _catalog(private_key)
    await store.catalog.fetch()
    assert store.catalog_requests[-1].headers["Authorization"] == (
        "Bearer private-catalog-token"
    )
    # A stale switch is refused; the current one returns to the store. The
    # private trust's higher revision does not bind the store's own history.
    with pytest.raises(CatalogRefusedError) as stale:
        await store.catalog.use_builtin_store(1)
    assert stale.value.code == "catalog_source_conflict"
    status = await store.catalog.use_builtin_store(2)
    assert status.builtin_store
    assert (status.revision, status.trust_revision) == (3, 1)
    assert await store.catalog.use_builtin_store(3) == status
    # The store's address keeps its own catalog history across the detour.
    store.served[0] = _catalog(store.publisher, revision=2)
    assert (await store.catalog.fetch()).claims.revision == 2
    assert "authorization" not in store.catalog_requests[-1].headers
    store.served[0] = store.original
    assert await store.refused() == "catalog_rollback_refused"


async def test_a_build_without_the_store_root_behaves_as_before(
    tmp_path: Path,
) -> None:
    """No embedded root: no built-in store, and its address is an ordinary one."""
    private_directory(tmp_path)
    client = StoreTrustClient(tmp_path / "store", embedded_root=tmp_path / "absent")
    catalog = HostCatalog(tmp_path, store=client)
    status = catalog.source_status()
    assert not (status.configured or status.builtin_store)
    assert not status.builtin_store_available
    with pytest.raises(CatalogRefusedError) as unconfigured:
        await catalog.fetch()
    assert unconfigured.value.code == "catalog_unconfigured"
    with pytest.raises(CatalogRefusedError) as unavailable:
        await catalog.use_builtin_store(0)
    assert unavailable.value.code == "catalog_store_unavailable"
    with pytest.raises(StoreTrustUnavailableError):
        client.load(offline=False)
    key = Ed25519PrivateKey.generate()
    status = await catalog.configure(
        CatalogSourceUpdate(
            expected_revision=0,
            base_url=CAPABILITY_STORE_CATALOG_URL,
            trust=RuntimeTrust(
                revision=1,
                expires_at=int(time.time()) + 3600,
                publishers={"fixture": key.public_key().public_bytes_raw().hex()},
            ),
        )
    )
    assert status.configured and not status.builtin_store
    assert not (tmp_path / "store").exists()


def test_the_shipped_store_root_is_signed_by_every_root_key(
    tmp_path: Path,
) -> None:
    """The shipped root verifies, and its online keys are split as publication requires.

    Both hardware root keys sign it, so either can sign the next version. The
    targets key, which decides what hosts trust, is not the key the unattended
    renewal holds for snapshot and timestamp.
    """
    client = StoreTrustClient(tmp_path, embedded_root=EMBEDDED_CAPABILITY_STORE_ROOT)
    root = Metadata[Root].from_bytes(EMBEDDED_CAPABILITY_STORE_ROOT.read_bytes())
    root.signed.verify_delegate("root", root.signed_bytes, root.signatures)
    for keyid in root.signed.roles["root"].keyids:
        root.signed.keys[keyid].verify_signature(
            root.signatures[keyid], root.signed_bytes
        )
    roles = root.signed.roles
    assert set(roles["targets"].keyids).isdisjoint(roles["timestamp"].keyids)
    assert roles["snapshot"].keyids == roles["timestamp"].keyids
    assert client.available


async def test_the_trusted_root_is_kept_where_an_ordinary_account_can_write_it(
    tmp_path: Path,
) -> None:
    """``root.json`` is the current trusted root on every platform.

    python-tuf makes it a symbolic link. An ordinary Windows account may not
    create one, so there it is a copy, and reading the store does not depend
    on the account's privileges.
    """
    store = _Store(tmp_path)
    store.publish(1)
    await store.catalog.fetch()
    metadata = tmp_path / "manager" / "store-trust" / "metadata"
    current = metadata / "root.json"
    history = metadata / "root_history" / "1.root.json"
    assert current.read_bytes() == history.read_bytes()
    assert current.is_symlink() == (sys.platform != "win32")


@pytest.mark.skipif(
    sys.platform == "win32", reason="the service snapshot is not ported to Windows"
)
def test_the_manager_snapshot_stages_package_data_beside_its_module(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The store root ships as a package file; the manager's staged copy carries it."""
    site = tmp_path / "site-packages"
    extensions = site / "skulk" / "extensions"
    (extensions / "__pycache__").mkdir(parents=True)
    (site / "skulk" / "__init__.py").write_text("")
    (extensions / "capability_store_root.json").write_text("{}")
    (extensions / "__pycache__" / "capability_store.cpython-313.pyc").write_bytes(b"0")
    (site / "skulk_pyo3_bindings").mkdir()
    (site / "skulk_pyo3_bindings" / "__init__.py").write_text("")
    resources = tmp_path / "resources"
    resources.mkdir()

    def site_path(name: str) -> str:
        del name  # purelib and platlib are the same isolated directory
        return str(site)

    def package_spec(name: str) -> importlib.machinery.ModuleSpec:
        return importlib.machinery.ModuleSpec(
            name, None, origin=str(site / name / "__init__.py")
        )

    def resource_root() -> Path:
        return resources

    monkeypatch.setattr(sys, "prefix", str(tmp_path / "environment"))
    monkeypatch.setattr(sysconfig, "get_path", site_path)
    monkeypatch.setattr(importlib.util, "find_spec", package_spec)
    monkeypatch.setattr(service_snapshot, "find_resources", resource_root)
    staged = {
        item.relative
        for item in service_snapshot._sources()  # pyright: ignore[reportPrivateUsage]
    }
    version = sys.version_info
    site_prefix = f"lib/python{version.major}.{version.minor}/site-packages/"
    assert site_prefix + "skulk/extensions/capability_store_root.json" in staged
    assert not any(name.endswith(".pyc") for name in staged)
    assert EMBEDDED_CAPABILITY_STORE_ROOT.parent.name == "extensions"


def _private_trust(
    key: Ed25519PrivateKey, revision: int, **extra: object
) -> RuntimeTrust:
    """A private catalog's discovery trust naming ``key`` for the fixture publisher."""
    return RuntimeTrust.model_validate(
        {
            "revision": revision,
            "expires_at": int(time.time()) + 3600,
            "publishers": {"fixture": key.public_key().public_bytes_raw().hex()},
            **extra,
        }
    )


async def _configure_refused(
    catalog: HostCatalog, update: CatalogSourceUpdate
) -> CatalogRefusal:
    with pytest.raises(CatalogRefusedError) as refused:
        await catalog.configure(update)
    return refused.value.code


async def test_each_catalog_address_keeps_its_own_trust_floor(tmp_path: Path) -> None:
    """A round trip through the store never lowers a private catalog's trust floor."""
    store = _Store(tmp_path)
    store.publish(1)
    await store.catalog.fetch()
    private_key = Ed25519PrivateKey.generate()
    held = _private_trust(private_key, 5, revoked_artifacts=("4" * 64,))
    await store.catalog.configure(
        CatalogSourceUpdate(
            expected_revision=1,
            base_url="https://private.example.test/",
            trust=held,
        )
    )
    status = await store.catalog.use_builtin_store(2)
    assert status.builtin_store and status.trust_revision == 1
    # Back at the private address, a stale trust from before revision 5 is
    # refused, as is another document at revision 5, though both are newer
    # than the store's trust the host held a moment ago.
    for stale in (
        _private_trust(private_key, 2),
        _private_trust(private_key, 5),
    ):
        assert (
            await _configure_refused(
                store.catalog,
                CatalogSourceUpdate(
                    expected_revision=3,
                    base_url="https://private.example.test/",
                    trust=stale,
                ),
            )
            == "catalog_trust_update_refused"
        )
    # The trust it accepted there before, and a newer one, are accepted.
    status = await store.catalog.configure(
        CatalogSourceUpdate(
            expected_revision=3, base_url="https://private.example.test/", trust=held
        )
    )
    assert (status.builtin_store, status.trust_revision) == (False, 5)
    status = await store.catalog.configure(
        CatalogSourceUpdate(expected_revision=4, trust=_private_trust(private_key, 6))
    )
    assert status.trust_revision == 6
    # The store kept its own floor across the detour as well.
    status = await store.catalog.use_builtin_store(5)
    assert status.trust_revision == 1


async def test_leaving_the_store_compares_only_the_private_catalogs_history(
    tmp_path: Path,
) -> None:
    """A private catalog's first trust is accepted whatever the store's revision."""
    store = _Store(tmp_path)
    store.publish(10)
    await store.catalog.fetch()
    assert store.trust_revision() == 10
    first = Ed25519PrivateKey.generate()
    status = await store.catalog.configure(
        CatalogSourceUpdate(
            expected_revision=1,
            base_url="https://private.example.test/",
            trust=_private_trust(first, 1),
        )
    )
    assert (status.builtin_store, status.trust_revision) == (False, 1)
    # Another document at the store's own revision is no conflict either.
    await store.catalog.use_builtin_store(2)
    status = await store.catalog.configure(
        CatalogSourceUpdate(
            expected_revision=3,
            base_url="https://other-private.example.test/",
            trust=_private_trust(Ed25519PrivateKey.generate(), 10),
        )
    )
    assert status.trust_revision == 10
    # Expiry still applies on the way out of the store.
    await store.catalog.use_builtin_store(4)
    assert (
        await _configure_refused(
            store.catalog,
            CatalogSourceUpdate(
                expected_revision=5,
                base_url="https://third-private.example.test/",
                trust=_private_trust(first, 1).model_copy(
                    update={"expires_at": int(time.time()) - 1}
                ),
            ),
        )
        == "catalog_trust_update_refused"
    )


async def test_a_state_from_before_per_address_trust_floors_keeps_its_floor(
    tmp_path: Path,
) -> None:
    """The current source's single floor carries over the first time the host leaves it."""
    store = _Store(tmp_path)
    store.publish(1)
    await store.catalog.fetch()
    private_key = Ed25519PrivateKey.generate()
    await store.catalog.configure(
        CatalogSourceUpdate(
            expected_revision=1,
            base_url="https://private.example.test/",
            trust=_private_trust(private_key, 5),
        )
    )
    # Rewrite the state as an earlier build kept it: no per-address floors.
    path = store.catalog.root / "catalog-state.json"
    record = TypeAdapter(dict[str, JsonValue])
    state = record.validate_json(path.read_bytes())
    floors = state["floors"]
    assert isinstance(floors, dict)
    state["floors"] = {
        key: value for key, value in floors.items() if not key.startswith("trust\n")
    }
    path.write_bytes(record.dump_json(state))
    await store.catalog.use_builtin_store(2)
    assert (
        await _configure_refused(
            store.catalog,
            CatalogSourceUpdate(
                expected_revision=3,
                base_url="https://private.example.test/",
                trust=_private_trust(private_key, 2),
            ),
        )
        == "catalog_trust_update_refused"
    )


async def test_an_older_trust_never_replaces_an_expired_one(tmp_path: Path) -> None:
    """Even with the store client's retained copy lost, only a newer revision renews."""
    store = _Store(tmp_path)
    store.publish(2, expires_in=3600)
    await store.catalog.fetch()
    store.client.retained_path.unlink()
    store.publish(1)
    later = int(time.time()) + 7200
    assert await store.refused(now=later) == "catalog_store_trust_unavailable"
    assert store.trust_revision() == 2
    store.publish(3)
    await store.catalog.fetch(now=later)
    assert store.trust_revision() == 3


async def test_a_slow_store_falls_back_to_its_retained_trust(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Switching back while the store answers slowly uses the trust it last verified."""
    store = _Store(tmp_path)
    store.publish(1)
    await store.catalog.fetch()
    private_key = Ed25519PrivateKey.generate()
    await store.catalog.configure(
        CatalogSourceUpdate(
            expected_revision=1,
            base_url="https://private.example.test/",
            trust=RuntimeTrust(
                revision=2,
                expires_at=int(time.time()) + 3600,
                publishers={
                    "fixture": private_key.public_key().public_bytes_raw().hex()
                },
            ),
        )
    )
    monkeypatch.setattr("skulk.extensions.runtime_catalog._STORE_TRUST_SECONDS", 0.2)
    store.repository.fetcher.delay = 0.4
    status = await store.catalog.use_builtin_store(2)
    assert status.builtin_store and status.trust_revision == 1


async def test_verified_store_trust_applies_to_the_catalog_only_when_newer(
    tmp_path: Path,
) -> None:
    """A renewal made outside a read keeps the built-in catalog's trust in step."""
    store = _Store(tmp_path)
    store.publish(1)
    await store.catalog.fetch()
    store.publish(2)
    renewed = store.client.load(offline=False)
    assert renewed.revision == 2
    assert await store.catalog.apply_store_trust(renewed)
    assert store.trust_revision() == 2
    # The store address's own trust floor rises with it, as a read's does.
    record = TypeAdapter(dict[str, JsonValue])
    floors = record.validate_json(
        (store.catalog.root / "catalog-state.json").read_bytes()
    )["floors"]
    assert isinstance(floors, dict)
    floor = floors[
        f"trust\n{CAPABILITY_STORE_CATALOG_URL}\n{CAPABILITY_STORE_CATALOG_DOCUMENT}"
    ]
    assert isinstance(floor, dict) and floor["revision"] == 2
    # The same, an older, or one arriving during another catalog operation
    # changes nothing.
    assert not await store.catalog.apply_store_trust(renewed)
    store.publish(3)
    newest = store.client.load(offline=False)
    async with store.catalog.guard:
        assert not await store.catalog.apply_store_trust(newest)
    assert store.trust_revision() == 2
    # Never on a private catalog.
    await store.catalog.configure(
        CatalogSourceUpdate(
            expected_revision=1,
            base_url="https://private.example.test/",
            trust=RuntimeTrust(
                revision=5,
                expires_at=int(time.time()) + 3600,
                publishers={
                    "fixture": store.publisher.public_key().public_bytes_raw().hex()
                },
            ),
        )
    )
    assert not await store.catalog.apply_store_trust(newest)
    assert store.trust_revision() == 5


async def test_a_private_catalogs_revocations_survive_a_round_trip_through_the_store(
    tmp_path: Path,
) -> None:
    """Revocations stay with their catalog address, never move to the store or elsewhere."""
    store = _Store(tmp_path)
    store.publish(1)
    await store.catalog.fetch()
    private_key = Ed25519PrivateKey.generate()
    revoked = _private_trust(
        private_key, 5, revoked_publishers=("gone",), revoked_artifacts=("4" * 64,)
    )
    await store.catalog.configure(
        CatalogSourceUpdate(
            expected_revision=1, base_url="https://private.example.test/", trust=revoked
        )
    )
    await store.catalog.use_builtin_store(2)
    # The store's trust is the store's: the private revocations stay behind.
    assert store.catalog.trust().revoked_publishers == ()
    state = (store.catalog.root / "catalog-state.json").read_bytes()
    assert b'"revocations"' in state
    # Back at the private address, a newer trust that omits them still has them.
    await store.catalog.configure(
        CatalogSourceUpdate(
            expected_revision=3,
            base_url="https://private.example.test/",
            trust=_private_trust(private_key, 6),
        )
    )
    trust = store.catalog.trust()
    assert (trust.revoked_publishers, trust.revoked_artifacts) == (
        ("gone",),
        ("4" * 64,),
    )
    # Another private address starts with none of them.
    await store.catalog.configure(
        CatalogSourceUpdate(
            expected_revision=4,
            base_url="https://other-private.example.test/",
            trust=_private_trust(private_key, 1),
        )
    )
    assert store.catalog.trust().revoked_artifacts == ()
    # And they are still there for the first address.
    await store.catalog.configure(
        CatalogSourceUpdate(
            expected_revision=5,
            base_url="https://private.example.test/",
            trust=_private_trust(private_key, 7),
        )
    )
    assert store.catalog.trust().revoked_artifacts == ("4" * 64,)
    # A host that never left a catalog with revocations keeps the document
    # shape earlier builds read.
    plain = _Store(tmp_path / "plain")
    plain.publish(1)
    await plain.catalog.fetch()
    assert (
        b'"revocations"' not in (plain.catalog.root / "catalog-state.json").read_bytes()
    )


async def test_the_host_assigns_the_next_revision_of_an_address(tmp_path: Path) -> None:
    """Asked to, the host numbers a trust above that address's own floor."""
    store = _Store(tmp_path)
    store.publish(10)
    await store.catalog.fetch()
    private_key = Ed25519PrivateKey.generate()
    status = await store.catalog.configure(
        CatalogSourceUpdate(
            expected_revision=1,
            base_url="https://private.example.test/",
            trust=_private_trust(private_key, 1),
            assign_trust_revision=True,
        )
    )
    assert status.assigns_trust_revisions and status.trust_revision == 1
    await store.catalog.use_builtin_store(2)
    # Re-added later with a new code: never refused as a rollback, whatever
    # revision the caller supplied.
    status = await store.catalog.configure(
        CatalogSourceUpdate(
            expected_revision=3,
            base_url="https://private.example.test/",
            trust=_private_trust(private_key, 1).model_copy(
                update={"expires_at": int(time.time()) + 7200}
            ),
            assign_trust_revision=True,
        )
    )
    assert status.trust_revision == 2
    # A caller choosing its own revision still meets the floor.
    assert (
        await _configure_refused(
            store.catalog,
            CatalogSourceUpdate(
                expected_revision=4, trust=_private_trust(private_key, 1)
            ),
        )
        == "catalog_trust_update_refused"
    )
    with pytest.raises(ValueError, match="requires the trust"):
        CatalogSourceUpdate(expected_revision=4, assign_trust_revision=True)


def _extended_catalog(key: Ed25519PrivateKey, *, revision: int = 1) -> bytes:
    """Sign the full sixteen-identifier listing using the explicit new protocol."""
    document = TypeAdapter(dict[str, JsonValue]).validate_json(
        _catalog(key, revision=revision)
    )
    claims = document["catalog"]
    assert isinstance(claims, dict)
    claims["protocol"] = 3
    entries = claims["entries"]
    assert isinstance(entries, list) and isinstance(entries[0], dict)
    entries[0]["descriptors"] = [f"example.op{i}@1.0.0" for i in range(16)]
    entries[0]["skulk_requires"] = ">=2.0.3,<3"
    return json.dumps(
        {"catalog": claims, "signature": key.sign(canonical_json(claims)).hex()}
    ).encode()


async def test_store_upgrade_preserves_legacy_floor_and_never_falls_back_after_acceptance(
    tmp_path: Path,
) -> None:
    """A genuine initial 404 is safe; an accepted v3 catalog cannot disappear silently."""
    store = _Store(tmp_path)
    store.publish(1)
    store.served[0] = _catalog(store.publisher, revision=3)
    await store.catalog.fetch()
    assert store.catalog.source().document_filename == CAPABILITY_STORE_CATALOG_DOCUMENT
    extended_url = (
        CAPABILITY_STORE_CATALOG_URL + CAPABILITY_STORE_EXTENDED_CATALOG_DOCUMENT
    )
    served = [_extended_catalog(store.publisher, revision=2)]
    status = [200]
    calls: list[str] = []

    def respond(request: httpx.Request) -> httpx.Response:
        calls.append(str(request.url))
        if request.url.path.endswith("catalog-v4.json"):
            return httpx.Response(404)
        if str(request.url) == extended_url:
            return httpx.Response(status[0], content=served[0])
        return httpx.Response(200, content=store.served[0])

    root = tmp_path / "manager"
    catalog = HostCatalog(
        root, store=store.client, transport=httpx.MockTransport(respond)
    )
    with pytest.raises(CatalogRefusedError, match="rollback"):
        await catalog.fetch()
    assert catalog.source().document_filename == CAPABILITY_STORE_CATALOG_DOCUMENT
    served[0] = _extended_catalog(store.publisher, revision=3)
    verified = await catalog.fetch()
    assert (
        catalog.source().document_filename == CAPABILITY_STORE_EXTENDED_CATALOG_DOCUMENT
    )
    assert catalog.source_status().builtin_store
    assert len(verified.entries[0].descriptors) == 16
    assert (
        catalog.accepted(verified.sha256, now=int(time.time())).sha256
        == verified.sha256
    )
    state = (root / "catalog-state.json").read_bytes()
    assert b"catalog.json" in state and b"catalog-v3.json" in state
    status[0] = 404
    calls.clear()
    reopened = HostCatalog(
        root, store=store.client, transport=httpx.MockTransport(respond)
    )
    with pytest.raises(CatalogRefusedError) as refused:
        await reopened.fetch()
    assert refused.value.status == 404 and calls == [
        CAPABILITY_STORE_CATALOG_URL + CAPABILITY_STORE_NATIVE_CATALOG_DOCUMENT,
        extended_url,
    ]
    assert (root / "catalog-state.json").read_bytes() == state


@pytest.mark.parametrize(
    "fault", ["signature", "malformed", "forbidden", "redirect", "protocol"]
)
async def test_store_upgrade_never_downgrades_an_invalid_extended_listing(
    tmp_path: Path, fault: str
) -> None:
    """Only genuine absence may use the older document; trust failures stay failures."""
    store = _Store(tmp_path)
    store.publish(1)
    await store.catalog.fetch()
    before = (tmp_path / "manager/catalog-state.json").read_bytes()
    calls: list[str] = []
    raw = _extended_catalog(store.publisher)
    code = 200
    if fault == "signature":
        raw = raw.replace(b'"signature": "', b'"signature": "00', 1)
    elif fault == "malformed":
        raw = b"{"
    elif fault == "forbidden":
        code = 403
    elif fault == "redirect":
        code = 302
    elif fault == "protocol":
        raw = _catalog(store.publisher)

    def respond(request: httpx.Request) -> httpx.Response:
        calls.append(str(request.url))
        if request.url.path.endswith("catalog-v4.json"):
            return httpx.Response(404)
        return httpx.Response(code, content=raw)

    catalog = HostCatalog(
        tmp_path / "manager", store=store.client, transport=httpx.MockTransport(respond)
    )
    with pytest.raises(ValueError):
        await catalog.fetch()
    assert calls == [
        CAPABILITY_STORE_CATALOG_URL + CAPABILITY_STORE_NATIVE_CATALOG_DOCUMENT,
        CAPABILITY_STORE_CATALOG_URL + CAPABILITY_STORE_EXTENDED_CATALOG_DOCUMENT,
    ]
    assert (tmp_path / "manager/catalog-state.json").read_bytes() == before


async def test_store_upgrade_does_not_reset_after_switching_to_a_private_catalog(
    tmp_path: Path,
) -> None:
    """Returning to Store keeps the accepted version and its own trust history."""
    store = _Store(tmp_path)
    store.publish(1)
    extended_url = (
        CAPABILITY_STORE_CATALOG_URL + CAPABILITY_STORE_EXTENDED_CATALOG_DOCUMENT
    )

    # A signed revision must retain identical bytes across repeated downloads.
    raw = _extended_catalog(store.publisher)

    def respond(request: httpx.Request) -> httpx.Response:
        if str(request.url) == extended_url:
            return httpx.Response(200, content=raw)
        return httpx.Response(404)

    catalog = HostCatalog(
        tmp_path / "manager", store=store.client, transport=httpx.MockTransport(respond)
    )
    await catalog.fetch()
    revision = catalog.source_status().revision
    trust = catalog.trust()
    await catalog.configure(
        CatalogSourceUpdate(
            expected_revision=revision,
            base_url="https://private.example.test/",
            document_filename="catalog.json",
            trust=trust,
        )
    )
    await catalog.use_builtin_store(revision + 1)
    assert (
        catalog.source().document_filename == CAPABILITY_STORE_EXTENDED_CATALOG_DOCUMENT
    )
    assert catalog.source_status().builtin_store
    await catalog.fetch()


async def test_store_upgrade_keeps_version_and_floor_when_retaining_bytes_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A crash between accepting v3 and retaining its bytes cannot restore v2."""
    from skulk.extensions import runtime_catalog

    store = _Store(tmp_path)
    store.publish(1)
    root = tmp_path / "manager"
    raw = _extended_catalog(store.publisher)
    status = [200]
    requests: list[str] = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request.url.path)
        if request.url.path.endswith("catalog-v4.json"):
            return httpx.Response(404)
        return httpx.Response(status[0], content=raw)

    transport = httpx.MockTransport(respond)
    catalog = HostCatalog(root, store=store.client, transport=transport)
    write = runtime_catalog.write_private

    def fail_saved_document(path: Path, content: bytes) -> None:
        if path.parent == root / "catalog":
            raise OSError("synthetic retained-document failure")
        write(path, content)

    with monkeypatch.context() as patch:
        patch.setattr(runtime_catalog, "write_private", fail_saved_document)
        with pytest.raises(OSError, match="retained-document"):
            await catalog.fetch()
    reopened = HostCatalog(root, store=store.client, transport=transport)
    assert (
        reopened.source().document_filename
        == CAPABILITY_STORE_EXTENDED_CATALOG_DOCUMENT
    )
    status[0] = 404
    requests.clear()
    with pytest.raises(CatalogRefusedError) as refused:
        await reopened.fetch()
    assert refused.value.status == 404
    assert requests == ["/catalog/catalog-v4.json", "/catalog/catalog-v3.json"]
    status[0] = 200
    verified = await reopened.fetch()
    assert reopened.accepted(verified.sha256, now=int(time.time())).document == raw


def _native_catalog(key: Ed25519PrivateKey, *, revision: int = 3) -> bytes:
    """Sign the independent catalog-four domain with unchanged legacy entries."""
    document = TypeAdapter(dict[str, JsonValue]).validate_json(
        _extended_catalog(key, revision=revision)
    )
    claims = document["catalog"]
    assert isinstance(claims, dict)
    claims["protocol"] = 4
    return canonical_json(
        {
            "catalog": claims,
            "signature": key.sign(b"skulk.catalog/4\0" + canonical_json(claims)).hex(),
        }
    )


@pytest.mark.parametrize("fault", ["missing", "signature", "protocol", "rollback"])
async def test_native_store_version_and_floor_survive_restart_and_source_switch(
    tmp_path: Path,
    fault: str,
) -> None:
    """Native acceptance is durable; neither absence nor a forged reply downgrades it."""
    store = _Store(tmp_path)
    store.publish(1)
    raw = [_native_catalog(store.publisher)]
    status = [200]
    requests: list[str] = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request.url.path)
        if request.url.path.endswith("catalog-v4.json"):
            return httpx.Response(status[0], content=raw[0])
        return httpx.Response(200, content=_extended_catalog(store.publisher))

    root = tmp_path / "manager"
    transport = httpx.MockTransport(respond)
    catalog = HostCatalog(root, store=store.client, transport=transport)
    verified = await catalog.fetch()
    assert verified.claims.protocol == 4
    assert requests == ["/catalog/catalog-v4.json"]
    revision = catalog.source_status().revision
    await catalog.configure(
        CatalogSourceUpdate(
            expected_revision=revision,
            base_url="https://private.example.test/",
            document_filename="catalog.json",
            trust=catalog.trust(),
        )
    )
    await catalog.use_builtin_store(revision + 1)
    assert (
        catalog.source().document_filename == CAPABILITY_STORE_NATIVE_CATALOG_DOCUMENT
    )
    before = (root / "catalog-state.json").read_bytes()
    if fault == "missing":
        status[0] = 404
    elif fault == "signature":
        fields = TypeAdapter(dict[str, JsonValue]).validate_json(raw[0])
        claims = fields["catalog"]
        assert isinstance(claims, dict)
        fields["signature"] = store.publisher.sign(canonical_json(claims)).hex()
        raw[0] = canonical_json(fields)
    elif fault == "protocol":
        raw[0] = _extended_catalog(store.publisher)
    else:
        raw[0] = _native_catalog(store.publisher, revision=2)
    requests.clear()
    reopened = HostCatalog(root, store=store.client, transport=transport)
    with pytest.raises(CatalogRefusedError):
        await reopened.fetch()
    assert requests == ["/catalog/catalog-v4.json"]
    assert (root / "catalog-state.json").read_bytes() == before


async def test_native_store_probe_authentication_failure_never_uses_legacy(
    tmp_path: Path,
) -> None:
    """Before first acceptance, only an actual 404 permits an older catalog."""
    store = _Store(tmp_path)
    store.publish(1)
    calls: list[str] = []

    def respond(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.path)
        return httpx.Response(200, content=_extended_catalog(store.publisher))

    catalog = HostCatalog(
        tmp_path / "manager", store=store.client, transport=httpx.MockTransport(respond)
    )
    with pytest.raises(CatalogRefusedError):
        await catalog.fetch()
    assert calls == ["/catalog/catalog-v4.json"]


SECOND_TRUST_TARGET = "v1/second-authority-trust.json"


def _two_authorities(
    root: Path,
) -> tuple[StoreRepository, StoreTrustClient, StoreTrustClient]:
    """One repository and two clients that share a cache directory."""
    repository = StoreRepository()
    embedded = root / "capability_store_root.json"
    embedded.write_bytes(repository.embedded_root)
    shared = root / "trust"
    capability = StoreTrustClient(
        shared, embedded_root=embedded, fetcher=repository.fetcher
    )
    second = StoreTrustClient(
        shared,
        embedded_root=embedded,
        fetcher=repository.fetcher,
        trust_target=SECOND_TRUST_TARGET,
    )
    return repository, capability, second


def test_a_second_trust_target_is_a_separate_authority(tmp_path: Path) -> None:
    repository, capability, second = _two_authorities(tmp_path)
    repository.publish_trust(
        trust_document(Ed25519PrivateKey.generate(), revision=3, publisher="apps")
    )
    repository.publish_trust(
        trust_document(Ed25519PrivateKey.generate(), revision=1, publisher="other"),
        trust_target=SECOND_TRUST_TARGET,
    )

    assert set(capability.load(offline=False).publishers) == {"apps"}
    assert set(second.load(offline=False).publishers) == {"other"}
    # The capability copy keeps the name hosts already hold.
    assert capability.retained_path.name == "last-known-good-trust.json"
    assert second.retained_path != capability.retained_path
    assert capability.load(offline=True).revision == 3
    assert second.load(offline=True).revision == 1


def test_an_unsigned_trust_target_never_borrows_another_authority(
    tmp_path: Path,
) -> None:
    repository, capability, second = _two_authorities(tmp_path)
    repository.publish_trust(
        trust_document(Ed25519PrivateKey.generate(), revision=1, publisher="apps")
    )
    assert set(capability.load(offline=False).publishers) == {"apps"}

    # The capability trust is verified and retained in the same directory,
    # and the second authority still has nothing.
    for offline in (False, True):
        with pytest.raises(StoreTrustUnavailableError):
            second.load(offline=offline)
    assert not second.retained_path.exists()


def test_each_trust_target_keeps_its_own_revision_floor(tmp_path: Path) -> None:
    repository, capability, second = _two_authorities(tmp_path)
    key = Ed25519PrivateKey.generate()
    repository.publish_trust(trust_document(key, revision=5, publisher="apps"))
    repository.publish_trust(
        trust_document(key, revision=2, publisher="other"),
        trust_target=SECOND_TRUST_TARGET,
    )
    assert capability.load(offline=False).revision == 5
    assert second.load(offline=False).revision == 2

    # An older document for the second target is refused on its own floor;
    # the capability target's higher revision plays no part.
    repository.publish_trust(
        trust_document(key, revision=1, publisher="other"),
        trust_target=SECOND_TRUST_TARGET,
    )
    assert second.load(offline=False).revision == 2
    assert capability.load(offline=False).revision == 5

    repository.publish_trust(
        trust_document(key, revision=3, publisher="other"),
        trust_target=SECOND_TRUST_TARGET,
    )
    assert second.load(offline=False).revision == 3
    assert capability.load(offline=False).revision == 5


@pytest.mark.parametrize(
    "trust_target",
    [
        "second-authority-trust.json",
        "../v1/second-authority-trust.json",
        "v1/nested/second-authority-trust.json",
        "v1/Second-Authority-Trust.json",
        "v1/second-authority-trust.txt",
        "https://example.invalid/v1/second-authority-trust.json",
    ],
)
def test_a_trust_target_must_be_a_versioned_json_path(
    tmp_path: Path, trust_target: str
) -> None:
    with pytest.raises(ValueError, match="versioned JSON target path"):
        StoreTrustClient(tmp_path / "trust", trust_target=trust_target)


def _sign_pq_metadata(repository: StoreRepository) -> None:
    """Serve a test companion for each of the repository's current role files."""
    base = repository.base_url
    online = pq_fixtures.fixture_key("online")
    roles = {
        "root": (repository.embedded_root, pq_fixtures.fixture_key("root"), 1),
        "targets": (repository.targets.to_bytes(), online, repository.publications),
        "snapshot": (repository.snapshot.to_bytes(), online, repository.publications),
        "timestamp": (repository.timestamp.to_bytes(), online, repository.timestamps),
    }
    for role, (data, key, version) in roles.items():
        name = f"{version}.{role}.json"
        repository.files[f"{base}metadata/{name}.mldsa"] = pq_fixtures.companion(
            name, data, key
        )


def _pq_store(
    root: Path, *, required: bool, timestamp: bool = True
) -> tuple[StoreRepository, StoreTrustClient, Ed25519PrivateKey]:
    """A store whose repository serves a post-quantum policy, checked against a test root."""
    repository = StoreRepository()
    publisher = Ed25519PrivateKey.generate()
    repository.publish_trust(trust_document(publisher, revision=1))
    policy, policy_companion = pq_fixtures.signed_policy(
        "skulkapps.foxlight.ai", required=required, timestamp=timestamp
    )
    base = repository.base_url
    repository.files[f"{base}pq/policy.json"] = policy
    repository.files[f"{base}pq/policy.json.mldsa"] = policy_companion
    _sign_pq_metadata(repository)
    manager = root / "manager"
    private_directory(manager)
    embedded = root / "capability_store_root.json"
    embedded.write_bytes(repository.embedded_root)
    client = StoreTrustClient(
        manager / "store-trust",
        embedded_root=embedded,
        fetcher=repository.fetcher,
        pq_root=pq_fixtures.fixture_root("skulkapps.foxlight.ai"),
    )
    return repository, client, publisher


def test_store_trust_verifies_post_quantum_companions_when_required(
    tmp_path: Path,
) -> None:
    repository, client, _ = _pq_store(tmp_path, required=True)
    assert client.load(offline=False).revision == 1
    assert any(
        url.endswith("1.targets.json.mldsa") for url in repository.fetcher.requests
    )
    assert any(
        url.endswith("1.timestamp.json.mldsa") for url in repository.fetcher.requests
    )


def test_store_trust_refuses_a_missing_companion_once_required(tmp_path: Path) -> None:
    repository, client, _ = _pq_store(tmp_path, required=True)
    del repository.files[f"{repository.base_url}metadata/1.snapshot.json.mldsa"]
    with pytest.raises(StoreTrustUnavailableError):
        client.load(offline=False)


def test_store_trust_keeps_its_retained_copy_when_a_required_refresh_fails(
    tmp_path: Path,
) -> None:
    repository, client, publisher = _pq_store(tmp_path, required=True)
    assert client.load(offline=False).revision == 1
    # A new publication whose companions never appear: a forged-classical
    # publication looks exactly like this to a reader.
    repository.publish_trust(trust_document(publisher, revision=2))
    assert client.load(offline=False).revision == 1


def test_store_trust_reports_missing_companions_while_optional(tmp_path: Path) -> None:
    repository, client, _ = _pq_store(tmp_path, required=False)
    del repository.files[f"{repository.base_url}metadata/1.snapshot.json.mldsa"]
    assert client.load(offline=False).revision == 1


def test_store_trust_uses_the_embedded_root_only_for_the_built_in_store(
    tmp_path: Path,
) -> None:
    built_in = StoreTrustClient(tmp_path / "a")
    assert built_in._pq_root() is not None  # pyright: ignore[reportPrivateUsage]
    other = StoreTrustClient(
        tmp_path / "b", base_url="https://private.example.test/trust/"
    )
    assert other._pq_root() is None  # pyright: ignore[reportPrivateUsage]


def _pq_catalog(
    root: Path, *, required: bool, signed: bool = True
) -> tuple[HostCatalog, list[httpx.Request]]:
    """A host reading the store catalog under a post-quantum store policy."""
    _, client, publisher = _pq_store(root, required=required)
    catalog_bytes = _catalog(publisher)
    name = "skulkapps.foxlight.ai/catalog/catalog.json"
    companion = pq_fixtures.companion(
        name,
        catalog_bytes if signed else b"another document",
        pq_fixtures.fixture_key("online"),
    )
    requests: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if str(request.url) == STORE_CATALOG:
            return httpx.Response(200, content=catalog_bytes)
        if str(request.url) == STORE_CATALOG + ".mldsa":
            return httpx.Response(200, content=companion)
        return httpx.Response(404)

    host = HostCatalog(
        root / "manager", transport=httpx.MockTransport(respond), store=client
    )
    return host, requests


async def test_store_catalog_with_a_valid_post_quantum_companion_is_read(
    tmp_path: Path,
) -> None:
    host, requests = _pq_catalog(tmp_path, required=True)
    verified = await host.fetch()
    assert verified.claims.publisher == "fixture"
    assert str(requests[-1].url) == STORE_CATALOG + ".mldsa"


async def test_store_catalog_without_a_valid_companion_is_refused_once_required(
    tmp_path: Path,
) -> None:
    host, _ = _pq_catalog(tmp_path, required=True, signed=False)
    with pytest.raises(CatalogRefusedError) as refused:
        await host.fetch()
    assert refused.value.code == "catalog_invalid"


async def test_store_catalog_companion_problems_are_reported_while_optional(
    tmp_path: Path,
) -> None:
    host, _ = _pq_catalog(tmp_path, required=False, signed=False)
    assert (await host.fetch()).claims.publisher == "fixture"


async def test_a_trickling_catalog_companion_counts_as_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import asyncio

    import skulk.extensions.runtime_catalog as runtime_catalog_module

    monkeypatch.setattr(runtime_catalog_module, "_COMPANION_SECONDS", 0.05)
    _, client, publisher = _pq_store(tmp_path, required=True)
    catalog_bytes = _catalog(publisher)

    async def respond(request: httpx.Request) -> httpx.Response:
        if str(request.url) == STORE_CATALOG:
            return httpx.Response(200, content=catalog_bytes)
        if str(request.url) == STORE_CATALOG + ".mldsa":
            await asyncio.sleep(5)
        return httpx.Response(404)

    host = HostCatalog(
        tmp_path / "manager", transport=httpx.MockTransport(respond), store=client
    )
    with pytest.raises(CatalogRefusedError) as refused:
        await host.fetch()
    assert refused.value.code == "catalog_invalid"


def test_the_store_policy_is_retained_even_when_a_role_check_fails(
    tmp_path: Path,
) -> None:
    repository, client, _ = _pq_store(tmp_path, required=True)
    del repository.files[f"{repository.base_url}metadata/1.snapshot.json.mldsa"]
    with pytest.raises(StoreTrustUnavailableError):
        client.load(offline=False)
    # The policy was accepted (its floor moved) before the snapshot check
    # failed, so publisher documents are still checked under it.
    assert client.needs_publisher_companion()


def test_a_refused_refresh_leaves_the_metadata_as_it_was(tmp_path: Path) -> None:
    repository, client, publisher = _pq_store(tmp_path, required=True)
    assert client.load(offline=False).revision == 1
    metadata = client.cache_dir / "metadata"
    before = (metadata / "targets.json").read_bytes()
    # Revision 2 arrives without companions, as a classical forgery would.
    repository.publish_trust(trust_document(publisher, revision=2))
    assert client.load(offline=False).revision == 1
    assert (metadata / "targets.json").read_bytes() == before
    assert not (client.cache_dir / ".metadata.before-refresh").exists()
    # Once the genuine companions are served, the update goes through.
    _sign_pq_metadata(repository)
    assert client.load(offline=False).revision == 2
