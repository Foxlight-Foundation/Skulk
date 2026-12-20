# pyright: reportPrivateUsage=false
"""Offline rehearsal with disposable fixture keys and a synthetic catalog.

Run the first-use example with
pytest src/skulk/engines/tests/test_offline_placement.py::test_first_use
No release credentials, network, inference, or running worker are involved.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, replace
from pathlib import Path

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from pydantic import JsonValue

from skulk.engines.artifact_facts import ArtifactSelection
from skulk.engines.compatibility_profiles import COMPATIBILITY_FEATURE
from skulk.engines.offline_catalog import CatalogSnapshot
from skulk.engines.offline_placement import (
    OfflinePlacement,
    ReaderSet,
    ReplanRequiredError,
    RuntimeFacts,
)
from skulk.engines.tests.package_fixtures import ECHO_ADAPTER, _archive
from skulk.engines.tests.test_artifact_facts import _LEGACY
from skulk.engines.verified_offers import (
    OfferCache,
    OfferDocuments,
    PackageUnavailableError,
    WorkerLane,
)
from skulk.extensions.runtime_artifacts import RuntimeTrust, canonical_json
from skulk.master.placement import PlacementError
from skulk.master.tests.conftest import create_node_memory, create_node_network
from skulk.master.tests.test_placement import place_instance_command
from skulk.provisioning.engine_install import (
    DirectoryPackageSource,
    activate_engine_generation,
    install_engine_package,
    rollback_engine,
    verify_installed_engine,
)
from skulk.provisioning.engine_packages import (
    EngineHost,
    VerifiedEnginePackage,
    verify_engine_manifest,
)
from skulk.provisioning.tests.engine_package_fixtures import (
    NOW,
    Claims,
    engine_claims,
    engine_claims_v2,
    sign_engine_claims,
)
from skulk.provisioning.tests.test_engine_index import _claims, _entry, _signed, _trust
from skulk.shared.types.common import NodeId
from skulk.shared.types.engine_pins import EnginePackagePin
from skulk.shared.types.memory import Memory
from skulk.shared.types.profiling import NodeResources

_NODE = NodeId("worker")
_ADMIN = NodeId("management")
_ENGINE = "foxlight-engines.example"
_TAG = "example-rocm"
_ID = "card_" + "a" * 52
_SELECTION = ArtifactSelection.model_validate_json(canonical_json(_LEGACY["selection"]))
_FACTS: Claims = {"architecture": "text", "hidden_size": 2048, "config": "present"}
_MARKER = COMPATIBILITY_FEATURE
_HOST = EngineHost(
    platform="linux-glibc-x86_64",
    lanes=frozenset({"rocm"}),
    compute_targets=frozenset({"gfx1151"}),
    skulk_version="2.6.1",  # Simulated profile reader only.
    control_protocols=(1, 2),
    python_version="3.13.1",
)


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _catalog(
    facts: Claims | None = _FACTS,
    *,
    snapshot: str = "example",
    quantization: str = "bf16",
    backend: str = "llama_cpp",
    bundle: Claims | None = None,
    binding: JsonValue = _LEGACY["artifact_facts"]["binding"],
) -> CatalogSnapshot:
    metadata: Claims = {"provenance": "community", "architecture": "legacy_family"}
    if facts is not None:
        metadata["artifact_facts"] = {
            **_LEGACY["artifact_facts"],
            "facts": facts,
            "binding": binding,
        }
    raw = canonical_json(
        {
            "schema_version": 2,
            "snapshot_id": snapshot,
            "generated_at": "2026-12-01T00:00:00Z",
            "published_by": "test",
            "note": "Unsigned example",
            "card_metadata": {_ID: metadata},
            "cards": [
                {
                    "schema_version": 2 if bundle else 1,
                    "card_id": _ID,
                    "alias": "community/unseen-derivative",
                    "model_ref": "community/unseen-derivative",
                    "artifact": {
                        "bundle": bundle,
                        "repository": _SELECTION.repository,
                        "revision": _SELECTION.revision,
                        "format": "mlx",
                        "quantization": quantization,
                    },
                    "card": {
                        "artifact_bundle": bundle,
                        "source_revision": _SELECTION.revision,
                        "storage_size": {"in_bytes": 1024**3},
                        "n_layers": 2,
                        "hidden_size": 2048,
                        "supports_tensor": False,
                        "tasks": ["TextGeneration"],
                        "family": "legacy_family",
                        "quantization": quantization,
                        "placement": {"compatible_backends": [backend]},
                    },
                }
            ],
        }
    )
    return CatalogSnapshot(raw, expected_sha256=_sha(raw))


def _descriptor(width: int = 2048, **updates: JsonValue) -> Claims:
    return {
        "schema_version": 2,
        "operations": {
            "chat": {
                "interface_version": 2,
                "features": ["text", "tools"],
                "required_features": [_MARKER],
                "extensions": {
                    _MARKER: {
                        "schema_version": 1,
                        "profiles": [
                            {
                                "all": [
                                    {"field": "hidden_size", "op": "eq", "value": width}
                                ]
                            }
                        ],
                    }
                },
            }
        },
        "artifact_formats": ["mlx"],
        "architectures": ["text"],
        "required_components": ["config"],
        "options_schema": {
            "type": "object",
            "additionalProperties": False,
            "properties": {"slots": {"type": "integer", "minimum": 1}},
        },
        "option_defaults": {"slots": 2},
        **updates,
    }


@dataclass(frozen=True)
class _Fixture:
    """One temporary build and the exact discovery documents covering it."""

    directory: Path
    package: VerifiedEnginePackage
    docs: OfferDocuments
    entry: Claims

    @property
    def digest(self) -> str:
        """Return the build identity from the verified test manifest."""
        return self.package.digest

    def stage(self, root: Path) -> Path:
        """Install this build below root and return its inactive generation path."""
        return install_engine_package(
            self.package, DirectoryPackageSource(self.directory), root=root
        ).root

    def activate(self, root: Path) -> None:
        """Point the test lane at this staged digest under root."""
        activate_engine_generation(_ENGINE, "rocm", self.digest, root=root)


@dataclass(frozen=True)
class _Store:
    """Package store isolated to a temporary directory and disposable publisher key."""

    root: Path
    key: Ed25519PrivateKey
    trust: RuntimeTrust

    def build(
        self,
        generation: int,
        descriptor: Claims | None,
        versions: str = ">=2.6.1,<3",
        *,
        adapter: bytes = ECHO_ADAPTER,
    ) -> _Fixture:
        """Write and verify a test generation with the requested descriptor and host range."""
        files = self.root.parent / f"fixture-{generation}"
        files.mkdir()
        archive = _archive()
        (files / "engine.tar.gz").write_bytes(archive)
        (files / "adapter.py").write_bytes(adapter)
        raw = None
        if descriptor is None:
            claims = engine_claims()
        else:
            claims, raw = engine_claims_v2(descriptor)
            (files / "descriptor.json").write_bytes(raw)
        claims.update(
            {
                "engine_id": _ENGINE,
                "generation": generation,
                "skulk_versions": versions,
                "archive": {
                    "filename": "engine.tar.gz",
                    "size": len(archive),
                    "sha256": _sha(archive),
                    "unpacked_size": 100000,
                    "executable": "bin/engine",
                },
                "adapter": {
                    "filename": "adapter.py",
                    "kind": "python",
                    "python_requires": ">=3.12",
                    "size": len(adapter),
                    "sha256": _sha(adapter),
                },
                "external_requirements": [],
                "conservative_overhead_bytes": generation * 1024**2,
            }
        )
        manifest = sign_engine_claims(self.key, claims)
        package = verify_engine_manifest(manifest, self.trust, now=NOW)
        entry = _entry(
            engine_id=_ENGINE,
            generation=generation,
            control_protocol=claims["control_protocol"],
            skulk_versions=versions,
            conservative_overhead_bytes=claims["conservative_overhead_bytes"],
            directory=f"{_ENGINE}/rocm/{package.digest}",
            manifest_digest=package.digest,
            download_bytes=len(archive) + len(adapter) + len(raw or b""),
        )
        return _Fixture(files, package, OfferDocuments(manifest, raw), entry)

    def index(self, *builds: _Fixture, revision: int = 1) -> bytes:
        """Return the signed index bytes for these builds at the given revision."""
        return _signed(
            self.key, _claims(*(item.entry for item in builds), revision=revision)
        )

    def planner(self, *builds: _Fixture) -> OfflinePlacement:
        """Create a single-worker planner from verified offers and the test catalog."""
        offers = OfferCache().refresh(
            self.index(*builds),
            {b.digest: b.docs for b in builds},
            trust=self.trust,
            now=NOW,
        )
        worker = WorkerLane(
            node_id=_NODE,
            engine_id=_ENGINE,
            lane="rocm",
            host=_HOST,
            root=self.root,
            trust=self.trust,
            now=NOW,
            offers=offers,
            allow_install=True,
        )
        catalog = _catalog()
        readers = frozenset({_NODE, _ADMIN})
        return OfflinePlacement(
            worker=worker,
            catalog=catalog,
            selection=_SELECTION,
            command=place_instance_command(catalog.card(_ID)),
            readers=ReaderSet(
                readers, {node: frozenset({_MARKER}) for node in readers}
            ),
            resources=NodeResources(backends=frozenset()),
            memory=create_node_memory(Memory.from_gb(64).in_bytes),
            network=create_node_network(),
            runtime=RuntimeFacts(device_memory_bytes=64 * 1024**3),
        )


@pytest.fixture(name="store")
def offline_store(tmp_path: Path) -> _Store:
    """Build a disposable signed store using a fresh test key and isolated package root."""
    key = Ed25519PrivateKey.generate()
    return _Store(tmp_path / "packages", key, _trust(key))


def test_first_use(store: _Store) -> None:
    """Same approval and exact package throughout offer, stage and activation."""
    build = store.build(1, _descriptor())
    planner = store.planner(build)
    preview = planner.preview()
    assert preview.source == "offered"
    assert preview.verdict and preview.verdict.result == "compatible"
    assert preview.decision and preview.decision.build == build.digest
    plan = planner.place(preview)
    assert plan.shard.resolved_engine_build == build.digest
    assert plan.shard.engine_options == {"slots": 2}
    assert plan.shard.engine_chat_features == ("text", "tools")
    assert planner.revalidate(plan) == "stage"
    build.stage(store.root)
    assert planner.revalidate(plan) == "activate"
    build.activate(store.root)
    assert planner.revalidate(plan) == "load"
    assert planner.preview().decision == preview.decision
    assert planner.place(explicit=True).preview.decision == preview.decision


def _pinned(
    planner: OfflinePlacement, digest: str | None, revision: int
) -> OfflinePlacement:
    pin = EnginePackagePin(
        node_id=_NODE,
        engine_id=_ENGINE,
        lane="rocm",
        pinned_build=digest,
        revision=revision,
    )
    return replace(planner, worker=replace(planner.worker, pin=pin))


def test_update_pin_and_rollback_do_not_mix_builds(store: _Store) -> None:
    """Keep descriptors, memory and options with the exact selected generation."""
    old = store.build(1, _descriptor())
    new = store.build(2, _descriptor(option_defaults={"slots": 8}))
    old.stage(store.root)
    old.activate(store.root)
    planner = store.planner(old, new)
    running = planner.place()
    assert running.shard.resolved_engine_build == old.digest
    assert running.shard.engine_options == {"slots": 2}
    assert planner.preview().source == "active"

    pinned = _pinned(planner, new.digest, 1)
    plan = pinned.place(explicit=True)
    assert plan.shard.resolved_engine_build == new.digest
    assert plan.shard.engine_options == {"slots": 8}
    assert plan.shard.memory_settings
    assert plan.shard.memory_settings.package_overhead_bytes == 2 * 1024**2
    assert pinned.revalidate(plan) == "stage"
    new.stage(store.root)
    assert pinned.revalidate(plan) == "activate"
    assert planner.preview().decision == running.preview.decision
    with pytest.raises(ReplanRequiredError):
        _pinned(planner, new.digest, 2).revalidate(plan)
    with pytest.raises(ReplanRequiredError):
        _pinned(planner, None, 3).revalidate(plan)
    with pytest.raises(ReplanRequiredError):
        _pinned(planner, old.digest, 4).revalidate(plan)
    assert _pinned(planner, "f" * 64, 5).preview().unavailable == "pin_unavailable"

    new.activate(store.root)
    assert pinned.revalidate(plan) == "load"
    released = _pinned(planner, None, 6)
    assert released.place().shard.resolved_engine_build == new.digest
    rollback = _pinned(planner, old.digest, 7)
    rollback = replace(rollback, worker=replace(rollback.worker, offers=OfferCache()))
    staged = rollback.place()
    assert staged.preview.source == "staged"
    assert staged.shard.engine_options == {"slots": 2}
    assert rollback.revalidate(staged) == "activate"
    rollback_engine(_ENGINE, "rocm", root=store.root)
    assert rollback.revalidate(staged) == "load"
    assert running.shard.resolved_engine_build == old.digest
    assert plan.shard.resolved_engine_build == new.digest
    assert plan.shard.engine_options == {"slots": 8}


def test_install_progress_and_active_pointer_drift(store: _Store) -> None:
    """Recheck the active pointer after staging and before admission."""
    old = store.build(1, _descriptor())
    new = store.build(2, _descriptor())
    planner = store.planner(old, new)
    plan = planner.place()
    assert plan.shard.resolved_engine_build == new.digest
    old.stage(store.root)
    old.activate(store.root)
    with pytest.raises(ReplanRequiredError):
        planner.revalidate(plan)
    with pytest.raises(ReplanRequiredError, match="preview_changed"):
        planner.place(plan.preview)
    new.stage(store.root)
    newer = _pinned(planner, new.digest, 1)
    assert newer.place().preview.source == "staged"
    assert planner.place().shard.resolved_engine_build == old.digest
    old_plan = planner.place()
    new.activate(store.root)
    with pytest.raises(ReplanRequiredError):
        planner.revalidate(old_plan)


def test_readiness_changes_even_at_identical_digest(store: _Store) -> None:
    """Reevaluate readiness when evidence changes without a new manifest digest."""
    older = store.build(1, None)
    build = store.build(2, _descriptor())
    planner = store.planner(older, build)
    index = store.index(older, build)
    cache = OfferCache().refresh(
        index, {older.digest: older.docs}, trust=store.trust, now=NOW
    )
    assert cache.readiness[older.digest] == "verified_schema_1"
    assert cache.readiness[build.digest] == "manifest_pending"
    for docs, reason in (
        (replace(build.docs, descriptor=None), "descriptor_pending"),
        (replace(build.docs, descriptor=b"{}"), "descriptor_mismatch"),
        (older.docs, "manifest_mismatch"),
        (replace(build.docs, manifest=b"{}"), "manifest_invalid"),
        (build.docs, "verified_schema_2"),
    ):
        cache = cache.refresh(index, {build.digest: docs}, trust=store.trust, now=NOW)
        assert cache.readiness[build.digest] == reason
        fresh = replace(planner, worker=replace(planner.worker, offers=cache))
        if docs == build.docs:
            assert fresh.place().shard.resolved_engine_build == build.digest
        else:
            assert fresh.preview().unavailable == reason
            with pytest.raises(PackageUnavailableError, match=reason):
                fresh.place(explicit=True)
    refreshed = cache.refresh(index, {}, trust=store.trust, now=NOW)
    assert refreshed.readiness == cache.readiness
    higher = cache.refresh(
        store.index(older, revision=2), {}, trust=store.trust, now=NOW
    )
    assert build.digest not in higher.readiness
    with pytest.raises(PackageUnavailableError, match="rollback"):
        higher.refresh(index, {}, trust=store.trust, now=NOW)
    with pytest.raises(PackageUnavailableError, match="equivocation"):
        cache.refresh(store.index(older), {}, trust=store.trust, now=NOW)


def test_signed_index_must_match_manifest_and_current_trust(store: _Store) -> None:
    """Refuse index drift and revoked packages even when the files are cached."""
    build = store.build(1, _descriptor())
    planner = store.planner(build)
    plan = planner.place()
    wrong = replace(build, entry={**build.entry, "conservative_overhead_bytes": 0})
    assert store.planner(wrong).preview().unavailable == "index_manifest_disagreement"
    pin = build.package.claims.descriptor
    assert pin
    revoked = _trust(store.key, revision=2, revoked_artifacts=[pin.sha256])
    for worker in (
        replace(planner.worker, trust=revoked),
        replace(planner.worker, now=NOW + 86_401),
        replace(planner.worker, trust=_trust(Ed25519PrivateKey.generate())),
        replace(planner.worker, allow_install=False),
        replace(planner.worker, packaged=True),
        replace(
            planner.worker, host=replace(_HOST, compute_targets=frozenset({"other"}))
        ),
    ):
        with pytest.raises(ReplanRequiredError):
            replace(planner, worker=worker).revalidate(plan)
    root = build.stage(store.root)
    build.activate(store.root)
    offline = replace(
        planner, worker=replace(planner.worker, now=NOW + 86_401, offers=OfferCache())
    )
    assert offline.revalidate(plan) == "load"
    assert (
        replace(offline, worker=replace(offline.worker, trust=revoked))
        .preview()
        .unavailable
        == "artifact_revoked"
    )
    adapter = verify_installed_engine(root).adapter
    adapter.write_bytes(b"X" * adapter.stat().st_size)
    with pytest.raises(ReplanRequiredError, match="installation_damaged"):
        planner.revalidate(plan)


@pytest.mark.parametrize("versions", [">2.6.0", ">=2.6.1", "~=2.6.1"])
def test_reader_floor_and_all_members(store: _Store, versions: str) -> None:
    """Check the version range and require the complete reader roster."""
    build = store.build(1, _descriptor(), versions)
    planner = store.planner(build)
    plan = planner.place()
    for readers in (
        None,
        ReaderSet(frozenset({_NODE, _ADMIN}), {_NODE: frozenset({_MARKER})}),
        ReaderSet(frozenset({_ADMIN}), {_ADMIN: frozenset({_MARKER})}),
        ReaderSet(frozenset({_NODE}), {_NODE: frozenset()}),
    ):
        mixed = replace(planner, readers=readers)
        assert mixed.preview().unavailable == "reader_unsupported"
        with pytest.raises(ReplanRequiredError, match="reader_unsupported"):
            mixed.revalidate(plan)
    for version in ("2.5.0", "2.5.1", "2.6.0"):
        worker = replace(planner.worker, host=replace(_HOST, skulk_version=version))
        assert not replace(planner, worker=worker).preview().eligible


@pytest.mark.parametrize(
    "versions", [">=2.6.0", ">=2.5,!=2.6.0", "<3", "==2.6.1", ">=2.6.1rc1"]
)
def test_inadequate_or_ambiguous_lower_bound(store: _Store, versions: str) -> None:
    """Reject profile ranges without a usable minimum reader version."""
    planner = store.planner(store.build(1, _descriptor(), versions))
    assert planner.preview().unavailable == "unsafe_host_floor"


def test_old_reader_selects_legacy_only_with_ordinary_route(store: _Store) -> None:
    """Preserve ordinary matching for legacy packages on older readers."""
    legacy = store.build(1, None, ">=2.5,<3")
    new = store.build(2, _descriptor())
    planner = store.planner(legacy, new)
    old = replace(
        planner,
        readers=None,
        worker=replace(planner.worker, host=replace(_HOST, skulk_version="2.6.0")),
    )
    assert old.preview().unavailable == "legacy_route_absent"
    catalog = _catalog(None, backend="example")
    direct = replace(
        old, catalog=catalog, command=place_instance_command(catalog.card(_ID))
    )
    assert direct.place().shard.resolved_engine_build == legacy.digest
    assert direct.preview().verdict and direct.preview().eligible
    unavailable = replace(direct, worker=planner.worker)
    assert unavailable.preview().unavailable == "reader_unsupported"
    with pytest.raises(PackageUnavailableError):
        unavailable.place(explicit=True)


@pytest.mark.parametrize(
    ("facts", "expected"),
    [
        (None, "unknown"),
        ({}, "unknown"),
        ({"hidden_size": 2048, "config": "present"}, "unknown"),
        ({"hidden_size": 2048, "architecture": "text"}, "unknown"),
        ({"architecture": "text", "config": "present"}, "unknown"),
        ({"hidden_size": 2048, "architecture": "not_supported"}, "incompatible"),
        ({"hidden_size": 2560}, "incompatible"),
        ({"config": "absent"}, "incompatible"),
        ({"tokenizer": "absent", **_FACTS}, "unknown"),
        ({**_FACTS, "format": "other"}, "unknown"),
        (_FACTS, "compatible"),
    ],
)
def test_missing_facts_and_hard_contradictions(
    store: _Store, facts: Claims | None, expected: str
) -> None:
    """Distinguish incomplete evidence from a verified technical exclusion."""
    base = store.planner(store.build(1, _descriptor()))
    planner = replace(base, catalog=_catalog(facts))
    preview = planner.preview()
    assert preview.verdict and preview.verdict.result == expected
    if expected == "incompatible":
        assert not preview.eligible
        with pytest.raises(PackageUnavailableError):
            planner.place(explicit=True)
        with pytest.raises(PlacementError):
            planner.place()
    else:
        plan = planner.place(preview)
        assert planner.revalidate(plan) == "stage"


@pytest.mark.parametrize(
    ("quantization", "expected"),
    [
        ("", "unknown"),
        ("bf16", "compatible"),
        ("fp8", "incompatible"),
    ],
)
def test_unknown_encoding_is_not_a_match(
    store: _Store, quantization: str, expected: str
) -> None:
    """Leave an unresolved encoding eligible without claiming compatibility."""
    base = store.planner(store.build(1, _descriptor(encodings=["bf16"])))
    catalog = _catalog(quantization=quantization)
    planner = replace(
        base, catalog=catalog, command=place_instance_command(catalog.card(_ID))
    )
    preview = planner.preview()
    assert preview.verdict and preview.verdict.result == expected


def test_bad_profile_disables_operation_even_on_direct_route(store: _Store) -> None:
    """Reject invalid required rules even on a previously supported route."""
    broken = _descriptor(
        operations={
            "chat": {
                "interface_version": 2,
                "features": ["text"],
                "required_features": [_MARKER],
            }
        }
    )
    planner = store.planner(store.build(1, broken))
    catalog = _catalog(backend="example")
    direct = replace(
        planner, catalog=catalog, command=place_instance_command(catalog.card(_ID))
    )
    assert direct.preview().unavailable == "feature_unsupported"
    with pytest.raises(PackageUnavailableError, match="feature_unsupported"):
        direct.place(explicit=True)


def test_replay_preserves_model_engine_order(store: _Store) -> None:
    """Honor a saved preference for the package over the built-in on the same worker."""
    build = store.build(1, _descriptor())
    build.stage(store.root)
    build.activate(store.root)
    planner = replace(
        store.planner(build),
        resources=NodeResources(backends=frozenset({"llama_cpp", "llama_cpp-vulkan"})),
    )
    assert planner.place().shard.resolved_backend == "llama_cpp-vulkan"
    preferred = replace(
        planner, model_engine_orders={planner.command.model_card.model_id: (_TAG,)}
    )
    plan = preferred.place()
    assert plan.shard.resolved_backend == _TAG
    assert preferred.place(exact=plan.instance).shard == plan.shard
    override = preferred.command.model_copy(update={"engine_order": ["llama_cpp"]})
    trial = replace(preferred, command=override).place()
    assert trial.shard.resolved_backend == "llama_cpp-vulkan"
    assert trial.instance.engine_order == ["llama_cpp"]
    assert preferred.place().shard.resolved_backend == _TAG


def test_missing_or_negative_package_preserves_automatic_builtin(store: _Store) -> None:
    """Preserve the built-in fallback when a package cannot serve a request."""
    build = store.build(1, _descriptor(width=4096))
    base = store.planner(build)
    stale = NodeResources(
        backends=frozenset({"llama_cpp", "llama_cpp-vulkan", _TAG}),
        engine_builds={_TAG: "b" * 64},
    )
    planner = replace(base, resources=stale)
    for attempt in (
        planner,
        replace(planner, worker=replace(planner.worker, offers=OfferCache())),
    ):
        plan = attempt.place()
        assert plan.shard.resolved_backend == "llama_cpp-vulkan"
        with pytest.raises(PackageUnavailableError):
            attempt.place(explicit=True)
        with pytest.raises(ReplanRequiredError):
            attempt.revalidate(plan)


def test_authorization_binds_selection_summary_and_exact_card(store: _Store) -> None:
    """Reject changes to the card, selected files or authenticated facts."""
    planner = store.planner(store.build(1, _descriptor()))
    plan = planner.place()
    first = plan.preview.decision
    assert first and first.evidence_sha256 and first.selection_sha256
    assert (
        replace(planner, catalog=_catalog(snapshot="new")).revalidate(plan) == "stage"
    )
    approved = replace(planner, catalog=_catalog(None))
    assert (
        approved.preview().decision
        and approved.catalog.authorize(
            planner.command.model_card, _SELECTION
        ).card_sha256
        == first.card_sha256
    )
    with pytest.raises(ValueError, match="catalog_digest_mismatch"):
        CatalogSnapshot(b"{}", expected_sha256="0" * 64)
    forged = planner.command.model_card.model_copy(update={"hidden_size": 123})
    with pytest.raises(ValueError, match="card_unauthorized"):
        replace(
            planner, command=planner.command.model_copy(update={"model_card": forged})
        ).preview()
    alternate = _SELECTION.model_copy(update={"index_file": _SELECTION.files[0].path})
    stale = replace(planner, selection=alternate)
    assert stale.preview().evidence_reason == "facts_unbound"
    changed = replace(planner, catalog=_catalog({**_FACTS, "layers": 12}))
    assert changed.preview().verdict == plan.preview.verdict
    for attempt in (
        approved,
        stale,
        changed,
        replace(planner, selection=None),
        replace(
            planner, selection=_SELECTION.model_copy(update={"revision": "b" * 40})
        ),
        replace(planner, selection=_SELECTION.model_copy(update={"root": "other"})),
        replace(
            planner,
            selection=_SELECTION.model_copy(update={"repository": "other/repository"}),
        ),
        replace(planner, catalog=_catalog({**_FACTS, "hidden_size": 2560})),
        replace(planner, catalog=_catalog(binding=None)),
    ):
        with pytest.raises(ReplanRequiredError):
            attempt.revalidate(plan)


def test_admission_options_and_shard_cannot_drift(store: _Store) -> None:
    """Refuse changes to placement inputs between planning and admission."""
    planner = store.planner(store.build(1, _descriptor()))
    model_id = planner.command.model_card.model_id
    configured = replace(planner, model_options={model_id: {"example": {"slots": 3}}})
    plan = configured.place()
    assert plan.shard.engine_options == {"slots": 3}
    command = planner.command.model_copy(update={"engine_options": {"slots": 4}})
    overridden = replace(configured, command=command)
    assert overridden.place().shard.engine_options == {"slots": 4}
    for attempt in (
        planner,
        overridden,
        replace(configured, runtime=RuntimeFacts(driver="6.3")),
    ):
        with pytest.raises(ReplanRequiredError):
            attempt.revalidate(plan)
    for update in (
        {"resolved_engine_build": "f" * 64},
        {"engine_options": {"slots": 8}},
        {"engine_options_digest": None},
        {"engine_chat_features": ("text",)},
        {"memory_settings": None},
        {"end_layer": 0},
        {"resolved_backend": "other-rocm"},
    ):
        with pytest.raises(ReplanRequiredError):
            configured.revalidate(
                replace(plan, shard=plan.shard.model_copy(update=update))
            )
    invalid = replace(
        planner,
        command=planner.command.model_copy(update={"engine_options": {"slots": 0}}),
    )
    assert invalid.preview().unavailable == "settings_invalid"
    starved = replace(
        configured,
        memory=create_node_memory(1024),
        runtime=RuntimeFacts(device_memory_bytes=1024),
    )
    with pytest.raises(PlacementError):
        starved.place()
    with pytest.raises(ReplanRequiredError):
        starved.revalidate(plan)


def test_runtime_requirements_are_independent(store: _Store) -> None:
    """Check driver, instruction and memory constraints independently."""
    build = store.build(
        1,
        _descriptor(
            runtime_requirements={
                "min_driver_version": "6.3",
                "instruction_sets": ["avx2"],
                "min_device_memory_bytes": 4096,
                "requires_unified_memory": True,
            }
        ),
    )
    base = store.planner(build)
    enough = RuntimeFacts("6.3", frozenset({"avx2"}), 4096, True)
    assert replace(base, runtime=enough).preview().eligible
    for runtime in (
        replace(enough, driver=None),
        replace(enough, driver="6.1"),
        replace(enough, instruction_sets=frozenset()),
        replace(enough, device_memory_bytes=4095),
        replace(enough, unified_memory=False),
    ):
        assert not replace(base, runtime=runtime).preview().eligible


def test_missing_structure_and_discrete_memory(store: _Store) -> None:
    """Keep incomplete structure distinct from an unmet device requirement."""
    planner = store.planner(
        store.build(1, _descriptor(excluded_structural_features=["unknown_structure"]))
    )
    preview = planner.preview()
    assert preview.verdict and preview.verdict.result == "unknown"
    assert preview.verdict.reason_code == "structural_requirements_unverified"
    with pytest.raises(PlacementError):
        replace(planner, runtime=RuntimeFacts(device_memory_bytes=1024)).place()


def test_requested_pin_scope_and_contradiction_override_direct_route(
    store: _Store,
) -> None:
    """Enforce exact pin scope and technical vetoes on direct routes."""
    old = store.build(1, _descriptor(width=4096))
    new = store.build(2, _descriptor())
    new.stage(store.root)
    new.activate(store.root)
    planner = store.planner(old, new)
    catalog = _catalog(backend="example")
    direct = replace(
        planner, catalog=catalog, command=place_instance_command(catalog.card(_ID))
    )
    assert direct.place().shard.resolved_engine_build == new.digest
    pinned = _pinned(direct, old.digest, 4)
    preview = pinned.preview()
    assert preview.decision and preview.decision.build == old.digest
    assert preview.verdict and preview.verdict.result == "incompatible"
    with pytest.raises(PlacementError):
        pinned.place()
    wrong = replace(pinned, worker=replace(pinned.worker, node_id=_ADMIN))
    assert wrong.preview().unavailable == "pin_scope_mismatch"
    assert direct.place().shard.resolved_engine_build == new.digest
