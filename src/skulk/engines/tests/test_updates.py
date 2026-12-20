"""Engine package discovery, separated staging, guarded activation, cancellation and reconciliation."""

import hashlib
import io
import json
import tarfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from skulk.engines.actions import EngineActionRefusedError, change_engine_package
from skulk.engines.inventory import (
    node_engine_package_report,
    read_engine_package_inventory,
)
from skulk.engines.on_demand import (
    constrain_resources_to_pins,
    engine_package_offers,
    recommended_engine_packages,
    with_available_engine_updates,
)
from skulk.engines.tests.package_fixtures import install_test_package
from skulk.engines.updates import (
    EngineUpdateService,
    refresh_engine_discovery,
    stage_engine_package,
)
from skulk.extensions.capability_store import StoreTrustClient
from skulk.extensions.runtime_artifacts import canonical_json
from skulk.extensions.tests.store_repository import StoreRepository, trust_document
from skulk.facts.testing import make_facts
from skulk.provisioning.engine_index import (
    ENGINE_INDEX_SIGNATURE_DOMAIN,
    EngineIndexClient,
    EngineIndexEntry,
)
from skulk.provisioning.engine_install import (
    InstalledEngine,
    active_engine_generation,
    installed_engine_generations,
    reconcile_engine_installations,
    rollback_engine_generation,
)
from skulk.provisioning.engine_packages import EngineLane
from skulk.provisioning.engine_trust import ENGINE_TRUST_TARGET, engine_trust_client
from skulk.provisioning.tests.engine_package_fixtures import (
    PUBLISHER,
    Claims,
    engine_claims,
    sign_engine_claims,
)
from skulk.shared.types.common import NodeId
from skulk.shared.types.engine_packages import EnginePackageOperation
from skulk.shared.types.engine_pins import EnginePackagePin, with_engine_pins
from skulk.shared.types.node_facts import GpuDeviceFact, NodeFacts
from skulk.shared.types.profiling import NodeResources

STORE = "https://store.invalid/engines/"
PLATFORM = "linux-glibc-x86_64"
ENGINE_ID = "foxlight.tensorfold"
LANE = "rocm"
TAG = "tensorfold-rocm"
BINARY = b"#!/bin/sh\necho engine\n"
ADAPTER = b"print('adapter')\n"

STRIX = GpuDeviceFact(
    vendor="amd",
    name="AMD GPU",
    detection_source="amdgpu_sysfs",
    gpu_architecture="gfx1151",
)


def _sha256(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def _archive(extra: bytes = b"") -> bytes:
    payload = BINARY + extra
    stream = io.BytesIO()
    with tarfile.open(fileobj=stream, mode="w:gz") as archive:
        info = tarfile.TarInfo("bin/engine")
        info.mode = 0o755
        info.size = len(payload)
        archive.addfile(info, io.BytesIO(payload))
    return stream.getvalue()


class _UpdateStore:
    """In-memory signed TUF trust + package index + package artifact store."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.now = int(time.time())
        self.key = Ed25519PrivateKey.generate()
        self.repository = StoreRepository()
        embedded = root / "capability_store_root.json"
        embedded.write_bytes(self.repository.embedded_root)
        self.trust_revision = 1
        self.repository.publish_trust(
            trust_document(self.key, revision=self.trust_revision, publisher=PUBLISHER),
            trust_target=ENGINE_TRUST_TARGET,
        )
        self.trust: StoreTrustClient = engine_trust_client(
            root / "engine-trust",
            embedded_root=embedded,
            fetcher=self.repository.fetcher,
        )
        self.served: dict[str, bytes] = {}
        self.seen: list[str] = []
        self.on_request: dict[str, threading.Event] = {}
        self.allow_request: dict[str, threading.Event] = {}
        self.index = EngineIndexClient(
            root / "engine-index",
            base_url=STORE,
            transport=httpx.MockTransport(self._respond),
        )
        self.packages = root / "packages"
        self.index_revision = 0
        self.entries: list[Claims] = []
        self.build_1 = self.publish_package(generation=1, version="1.3.1")

    def _respond(self, request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        self.seen.append(url)
        started = self.on_request.get(url)
        if started is not None:
            started.set()
        gate = self.allow_request.get(url)
        if gate is not None:
            gate.wait(timeout=5.0)
        content = self.served.get(url)
        return (
            httpx.Response(404)
            if content is None
            else httpx.Response(200, content=content)
        )

    @property
    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self._respond)

    def publish_package(
        self,
        *,
        generation: int,
        version: str = "1.3.2",
        channel: str = "stable",
        lane: str = LANE,
        extra_bytes: bytes = b"",
    ) -> str:
        archive = _archive(extra_bytes)
        claims = engine_claims()
        claims.update(
            engine_id=ENGINE_ID,
            engine_version=version,
            generation=generation,
            lane=lane,
            compute_targets=["gfx1151"] if lane == "rocm" else [],
            skulk_versions=">=2,<99",
            control_protocol={"minimum": 1, "maximum": 2},
            issued_at=self.now - 60,
            expires_at=self.now + 3600,
            external_requirements=[],
            archive={
                "filename": "engine.tar.gz",
                "size": len(archive),
                "sha256": _sha256(archive),
                "unpacked_size": max(1_000_000, len(BINARY) + len(extra_bytes) + 4096),
                "executable": "bin/engine",
            },
            adapter={
                "filename": "adapter.py",
                "size": len(ADAPTER),
                "sha256": _sha256(ADAPTER),
                "kind": "python",
                "python_requires": ">=3.12",
            },
        )
        digest = _sha256(canonical_json(claims))
        directory = f"{ENGINE_ID}/{lane}/{digest}"
        manifest = sign_engine_claims(self.key, claims)
        self.served[f"{STORE}{directory}/manifest.json"] = manifest
        self.served[f"{STORE}{directory}/engine.tar.gz"] = archive
        self.served[f"{STORE}{directory}/adapter.py"] = ADAPTER
        self.entries.append(
            {
                "engine_id": ENGINE_ID,
                "engine_version": version,
                "generation": generation,
                "channel": channel,
                "platform": PLATFORM,
                "lane": lane,
                "compute_targets": ["gfx1151"] if lane == "rocm" else [],
                "skulk_versions": ">=2,<99",
                "control_protocol": {"minimum": 1, "maximum": 2},
                "adapter_python_requires": ">=3.12",
                "manifest_digest": digest,
                "directory": directory,
                "download_bytes": len(archive) + len(ADAPTER),
                "conservative_overhead_bytes": 2 * 1024**3,
            }
        )
        self.publish_index()
        return digest

    def write_local_bundle(self, digest: str, destination: Path) -> Path:
        destination.mkdir(parents=True, exist_ok=True)
        prefix = f"{STORE}{ENGINE_ID}/{LANE}/{digest}/"
        for filename in ("manifest.json", "engine.tar.gz", "adapter.py"):
            (destination / filename).write_bytes(self.served[prefix + filename])
        return destination

    def publish_index(self) -> None:
        self.index_revision += 1
        claims: Claims = {
            "schema_version": 1,
            "publisher": PUBLISHER,
            "revision": self.index_revision,
            "issued_at": self.now - 60,
            "expires_at": self.now + 3600,
            "entries": list(self.entries),
        }
        signature = self.key.sign(
            ENGINE_INDEX_SIGNATURE_DOMAIN + canonical_json(claims)
        ).hex()
        self.served[f"{STORE}index-v1.json"] = json.dumps(
            {"index": claims, "signature": signature}
        ).encode("utf-8")

    def revoke(
        self,
        *,
        artifacts: tuple[str, ...] = (),
        publishers: tuple[str, ...] = (),
    ) -> None:
        self.trust_revision += 1
        doc = trust_document(
            self.key,
            revision=self.trust_revision,
            publisher=PUBLISHER,
            revoked_artifacts=artifacts,
            revoked_publishers=publishers,
        )
        self.repository.publish_trust(doc, trust_target=ENGINE_TRUST_TARGET)
        self.trust.load(offline=False, now=self.now)


@pytest.fixture
def store(tmp_path: Path) -> _UpdateStore:
    return _UpdateStore(tmp_path)


@pytest.fixture
def strix() -> NodeFacts:
    return make_facts(platform="linux", gpus=(STRIX,))


@pytest.mark.parametrize("whole_lane", [False, True])
@pytest.mark.parametrize(
    ("cause", "code"),
    [
        ("deny", "node_unavailable"),
        ("stale", "active_build_changed"),
        ("cancel", "install_cancelled"),
        ("cancel_in_guard", "install_cancelled"),
        ("allow", None),
    ],
)
def test_remove_authorizes_before_mutation(
    tmp_path: Path, strix: NodeFacts, whole_lane: bool, cause: str, code: str | None
) -> None:
    """Recheck the expected active, cancellation and authorization on either removal."""
    root = tmp_path / "packages"
    old = install_test_package(tmp_path, root)
    active = install_test_package(tmp_path, root, generation=2)
    service = EngineUpdateService()
    authorized: list[object] = []

    def guard(target: object) -> None:
        authorized.append(target)
        if cause == "deny":
            raise EngineActionRefusedError("node_unavailable", "worker retired")
        if cause == "cancel_in_guard":
            service.cancel_operation("remove")

    def update(operation: EnginePackageOperation) -> None:
        if cause == "cancel" and operation.phase == "verifying_metadata":
            service.cancel_operation(operation.operation_id)

    result = service.run_operation(
        operation_id="remove",
        node_id="worker",
        kind="remove",
        engine_id=ENGINE_ID,
        lane=LANE,
        facts=strix,
        root=root,
        target_build=None if whole_lane else old.digest,
        expected_active_build=old.digest if cause == "stale" else active.digest,
        authorize_commit=guard,
        on_update=update,
    )
    assert result.error_code == code
    assert authorized == ([] if cause in {"stale", "cancel"} else [None])
    if code is None:
        assert result.phase == "completed"
        assert not old.root.exists()
        assert active.root.exists() is not whole_lane
    else:
        assert result.phase == (
            "cancelled" if code == "install_cancelled" else "failed"
        )
        assert old.root.exists() and active.root.exists()
        assert active_engine_generation(ENGINE_ID, LANE, root=root) == active.digest


def test_up1_independent_update_and_pin_inventory_without_network(
    store: _UpdateStore, strix: NodeFacts
) -> None:
    """Installed & pinned lanes independently report channel updates with zero network I/O."""
    service = EngineUpdateService()
    # Install and activate generation 1.
    op = service.run_operation(
        operation_id="op-init",
        node_id="node-a",
        kind="update",
        facts=strix,
        engine_id=ENGINE_ID,
        lane=LANE,
        target_build=store.build_1,
        trust_client=store.trust,
        index_client=store.index,
        transport=store.transport,
        store_url=STORE,
        root=store.packages,
        platform_name=PLATFORM,
        now=store.now,
    )
    assert op.phase == "completed"
    assert op.committed_active_build == store.build_1

    # Publish generation 2 and refresh discovery once (does NOT activate gen 2).
    build_2 = store.publish_package(generation=2, version="1.4.0")
    refresh_engine_discovery(
        offline=False,
        trust_client=store.trust,
        index_client=store.index,
        now=store.now,
    )
    assert (
        active_engine_generation(ENGINE_ID, LANE, root=store.packages) == store.build_1
    )

    # Now clear network log and inspect inventory purely from disk/cache!
    store.seen.clear()
    disk_report = node_engine_package_report(root=store.packages)
    facts_with_builds = strix.model_copy(
        update={"engine_package_builds": disk_report.builds}
    )
    offers = engine_package_offers(
        facts_with_builds,
        environ={},
        trust_client=store.trust,
        index_client=store.index,
        platform_name=PLATFORM,
        now=store.now,
    )
    recs = recommended_engine_packages(
        facts_with_builds,
        environ={},
        trust_client=store.trust,
        index_client=store.index,
        platform_name=PLATFORM,
        now=store.now,
    )
    assert offers == {}  # Held lane is not offered as first-use install.
    assert recs[TAG].manifest_digest == build_2

    pin = EnginePackagePin(
        node_id=NodeId("node-a"),
        engine_id=ENGINE_ID,
        lane=LANE,
        revision=3,
        pinned_build=store.build_1,
    )
    rows = with_engine_pins(
        with_available_engine_updates(disk_report.packages, offers, recs),
        {pin.slot: pin},
    )
    assert store.seen == []  # Zero network I/O during inventory collection!
    assert len(rows) == 1
    row = rows[0]
    assert row.status == "active"
    assert row.build == store.build_1
    assert row.generation == 1
    assert row.installed_builds == (store.build_1,)
    assert row.pinned_build == store.build_1
    assert row.pin_revision == 3
    assert row.available_build == build_2
    assert row.available_engine_version == "1.4.0"
    assert row.available_generation == 2
    assert row.available_channel == "stable"
    assert row.available_download_bytes == recs[TAG].download_bytes
    assert row.update_available is True


def test_up2_separated_staging_idempotent_reuse_and_local_bundle(
    store: _UpdateStore, strix: NodeFacts, tmp_path: Path
) -> None:
    """stage downloads into side-by-side generation without changing active pointer."""
    build_2 = store.publish_package(generation=2, version="1.4.0")
    service = EngineUpdateService()

    # Stage without target_build resolves channel recommendation (build_2) and does not activate.
    staged_op = service.run_operation(
        operation_id="stage-gen2",
        node_id="node-a",
        kind="stage",
        facts=strix,
        engine_id=ENGINE_ID,
        lane=LANE,
        trust_client=store.trust,
        index_client=store.index,
        transport=store.transport,
        store_url=STORE,
        root=store.packages,
        platform_name=PLATFORM,
        now=store.now,
    )
    assert staged_op.phase == "completed"
    assert staged_op.target_build == build_2
    assert staged_op.committed_active_build is None
    assert active_engine_generation(ENGINE_ID, LANE, root=store.packages) is None
    assert installed_engine_generations(ENGINE_ID, LANE, root=store.packages) == (
        build_2,
    )

    # Staged-only lane reports status='staged' with no duplicate 'offered' row.
    disk_report = node_engine_package_report(root=store.packages)
    assert len(disk_report.packages) == 1
    assert disk_report.packages[0].status == "staged"
    assert disk_report.packages[0].installed_builds == (build_2,)

    # Re-staging an already-installed intact digest performs ZERO network fetches!
    store.seen.clear()
    restaged = stage_engine_package(
        ENGINE_ID,
        LANE,
        strix,
        target_build=build_2,
        trust_client=store.trust,
        index_client=store.index,
        transport=store.transport,
        store_url=STORE,
        root=store.packages,
        platform_name=PLATFORM,
        now=store.now,
    )
    assert restaged.digest == build_2
    assert store.seen == []

    # Air-gapped local signed bundle import (offline=True, zero network fetches).
    bundle_dir = store.write_local_bundle(store.build_1, tmp_path / "airgap-bundle")
    store.seen.clear()
    imported = stage_engine_package(
        ENGINE_ID,
        LANE,
        strix,
        bundle_path=bundle_dir,
        offline=True,
        trust_client=store.trust,
        index_client=store.index,
        transport=store.transport,
        store_url=STORE,
        root=store.packages,
        platform_name=PLATFORM,
        now=store.now,
    )
    assert imported.digest == store.build_1
    assert store.seen == []
    assert set(installed_engine_generations(ENGINE_ID, LANE, root=store.packages)) == {
        store.build_1,
        build_2,
    }
    assert active_engine_generation(ENGINE_ID, LANE, root=store.packages) is None


def test_up2_withdrawn_recommendation_resilience_and_revocation_refusal(
    store: _UpdateStore, strix: NodeFacts
) -> None:
    """Withdrawn builds still stage by exact digest and activate; revoked ones are refused."""
    withdrawn_staged = store.build_1
    withdrawn_remote = store.publish_package(generation=2, version="1.3.5")
    current_rec = store.publish_package(generation=3, version="1.4.0")

    # Stage build_1 while published.
    stage_engine_package(
        ENGINE_ID,
        LANE,
        strix,
        target_build=withdrawn_staged,
        trust_client=store.trust,
        index_client=store.index,
        transport=store.transport,
        store_url=STORE,
        root=store.packages,
        platform_name=PLATFORM,
        now=store.now,
    )

    # Prune both build_1 and build_2 from the active store index recommendations!
    store.entries = [
        entry for entry in store.entries if entry["manifest_digest"] == current_rec
    ]
    store.publish_index()
    refresh_engine_discovery(
        offline=False,
        trust_client=store.trust,
        index_client=store.index,
        now=store.now,
    )

    service = EngineUpdateService()
    # 1) Already-staged withdrawn build activates cleanly!
    act_1 = service.run_operation(
        operation_id="act-withdrawn-1",
        node_id="node-a",
        kind="activate",
        facts=strix,
        engine_id=ENGINE_ID,
        lane=LANE,
        target_build=withdrawn_staged,
        trust_client=store.trust,
        root=store.packages,
    )
    assert act_1.phase == "completed"
    assert (
        active_engine_generation(ENGINE_ID, LANE, root=store.packages)
        == withdrawn_staged
    )

    # 2) Unstaged withdrawn build still within manifest validity window stages by exact digest!
    stage_2 = service.run_operation(
        operation_id="stage-withdrawn-2",
        node_id="node-a",
        kind="stage",
        facts=strix,
        engine_id=ENGINE_ID,
        lane=LANE,
        target_build=withdrawn_remote,
        trust_client=store.trust,
        index_client=store.index,
        transport=store.transport,
        store_url=STORE,
        root=store.packages,
        platform_name=PLATFORM,
        now=store.now,
    )
    assert stage_2.phase == "completed"
    assert stage_2.target_build == withdrawn_remote

    # 3) Revoking withdrawn_remote in trust refuses activation AND re-staging!
    store.revoke(artifacts=(withdrawn_remote,))
    refused_act = service.run_operation(
        operation_id="act-revoked-2",
        node_id="node-a",
        kind="activate",
        facts=strix,
        engine_id=ENGINE_ID,
        lane=LANE,
        target_build=withdrawn_remote,
        trust_client=store.trust,
        root=store.packages,
    )
    assert refused_act.phase == "failed"
    assert refused_act.error_code == "artifact_revoked"
    assert (
        active_engine_generation(ENGINE_ID, LANE, root=store.packages)
        == withdrawn_staged
    )

    # 4) Revoking the publisher refuses activation too!
    store.revoke(publishers=(PUBLISHER,))
    refused_pub = service.run_operation(
        operation_id="act-revoked-pub",
        node_id="node-a",
        kind="activate",
        facts=strix,
        engine_id=ENGINE_ID,
        lane=LANE,
        target_build=withdrawn_remote,
        trust_client=store.trust,
        root=store.packages,
    )
    assert refused_pub.phase == "failed"
    assert refused_pub.error_code == "trust_refused"


def test_guarded_activation_expected_active_build_and_pin_conflicts(
    store: _UpdateStore, strix: NodeFacts
) -> None:
    """expected_active_build and pinned_build prevent stale/conflicting pointer flips."""
    build_2 = store.publish_package(generation=2, version="1.4.0")
    service = EngineUpdateService()

    # Stage both builds without activating.
    for idx, digest in enumerate((store.build_1, build_2), start=1):
        res = service.run_operation(
            operation_id=f"stage-{idx}",
            node_id="node-a",
            kind="stage",
            facts=strix,
            engine_id=ENGINE_ID,
            lane=LANE,
            target_build=digest,
            trust_client=store.trust,
            index_client=store.index,
            transport=store.transport,
            store_url=STORE,
            root=store.packages,
            platform_name=PLATFORM,
            now=store.now,
        )
        assert res.phase == "completed"

    # Guarding expected_active_build=store.build_1 when active is None fails with active_build_changed.
    stale_none = service.run_operation(
        operation_id="act-stale-1",
        node_id="node-a",
        kind="activate",
        facts=strix,
        engine_id=ENGINE_ID,
        lane=LANE,
        target_build=store.build_1,
        expected_active_build=store.build_1,
        trust_client=store.trust,
        root=store.packages,
    )
    assert stale_none.phase == "failed"
    assert stale_none.error_code == "active_build_changed"

    # Explicit expected_active_build=None with require_expected_active_build=True succeeds!
    first_act = service.run_operation(
        operation_id="act-first",
        node_id="node-a",
        kind="activate",
        facts=strix,
        engine_id=ENGINE_ID,
        lane=LANE,
        target_build=store.build_1,
        expected_active_build=None,
        require_expected_active_build=True,
        trust_client=store.trust,
        root=store.packages,
    )
    assert first_act.phase == "completed"
    assert first_act.committed_active_build == store.build_1

    # Now require_expected_active_build=True with expected_active_build=None fails because build_1 is active!
    stale_after = service.run_operation(
        operation_id="act-stale-2",
        node_id="node-a",
        kind="activate",
        facts=strix,
        engine_id=ENGINE_ID,
        lane=LANE,
        target_build=build_2,
        expected_active_build=None,
        require_expected_active_build=True,
        trust_client=store.trust,
        root=store.packages,
    )
    assert stale_after.phase == "failed"
    assert stale_after.error_code == "active_build_changed"

    # Pinning to build_1 allows staging another build_3, but refuses activating build_2!
    build_3 = store.publish_package(generation=3, version="1.5.0")
    stage_while_pinned = service.run_operation(
        operation_id="stage-while-pinned",
        node_id="node-a",
        kind="stage",
        facts=strix,
        engine_id=ENGINE_ID,
        lane=LANE,
        target_build=build_3,
        pinned_build=store.build_1,
        trust_client=store.trust,
        index_client=store.index,
        transport=store.transport,
        store_url=STORE,
        root=store.packages,
        platform_name=PLATFORM,
        now=store.now,
    )
    assert stage_while_pinned.phase == "completed"

    pin_refused = service.run_operation(
        operation_id="act-pin-conflict",
        node_id="node-a",
        kind="activate",
        facts=strix,
        engine_id=ENGINE_ID,
        lane=LANE,
        target_build=build_2,
        expected_active_build=store.build_1,
        pinned_build=store.build_1,
        trust_client=store.trust,
        root=store.packages,
    )
    assert pin_refused.phase == "failed"
    assert pin_refused.error_code == "pin_conflict"
    assert (
        active_engine_generation(ENGINE_ID, LANE, root=store.packages) == store.build_1
    )

    # Direct change_engine_package enforces the same guards.
    with pytest.raises(EngineActionRefusedError) as exc_info:
        change_engine_package(
            ENGINE_ID,
            LANE,
            "activate",
            build_2,
            builds_in_use=frozenset(),
            root=store.packages,
            pinned_build=store.build_1,
        )
    assert exc_info.value.code == "pin_conflict"


def test_up3_idempotency_progress_eviction_and_cancellation_boundaries(
    store: _UpdateStore, strix: NodeFacts
) -> None:
    """Idempotent operation_id, bounded eviction, pre-flip cancel vs post-flip commit."""
    # Large archive (> 2 MiB) so chunked download progress is observed across blocks.
    large_build = store.publish_package(
        generation=2, version="1.4.0", extra_bytes=b"x" * (2 * 1024 * 1024 + 50_000)
    )
    service = EngineUpdateService(max_operations=4)
    observed: list[EnginePackageOperation] = []

    done_op = service.run_operation(
        operation_id="op-progress",
        node_id="node-a",
        kind="update",
        facts=strix,
        engine_id=ENGINE_ID,
        lane=LANE,
        target_build=store.build_1,
        on_update=observed.append,
        trust_client=store.trust,
        index_client=store.index,
        transport=store.transport,
        store_url=STORE,
        root=store.packages,
        platform_name=PLATFORM,
        now=store.now,
    )
    assert done_op.phase == "completed"
    phases = [snap.phase for snap in observed]
    assert phases[0] == "queued"
    assert "verifying_metadata" in phases
    assert "downloading" in phases
    assert "unpacking" in phases
    assert "activating" in phases
    assert phases[-1] == "completed"

    # Repeating the same operation_id returns the exact existing record idempotently!
    store.seen.clear()
    repeated = service.run_operation(
        operation_id="op-progress",
        node_id="node-a",
        kind="update",
        facts=strix,
        engine_id=ENGINE_ID,
        lane=LANE,
        target_build=store.build_1,
        trust_client=store.trust,
        index_client=store.index,
        transport=store.transport,
        store_url=STORE,
        root=store.packages,
        platform_name=PLATFORM,
        now=store.now,
    )
    assert repeated == done_op
    assert store.seen == []

    # A stale success does not authorize a different digest, owner or pin revision.
    for changed_build, owner, revision in (
        (large_build, None, None),
        (store.build_1, "new-owner", None),
        (store.build_1, None, 1),
    ):
        with pytest.raises(EngineActionRefusedError) as replay:
            service.run_operation(
                operation_id="op-progress",
                node_id="node-a",
                kind="update",
                facts=strix,
                engine_id=ENGINE_ID,
                lane=LANE,
                target_build=changed_build,
                root=store.packages,
                request_owner=owner,
                expected_pin_revision=revision,
            )
        assert replay.value.code == "operation_id_conflict"
    assert store.seen == []

    # Reusing an existing operation_id for a different kind is refused cleanly.
    with pytest.raises(EngineActionRefusedError) as conflict:
        service.run_operation(
            operation_id="op-progress",
            node_id="node-a",
            kind="remove",
            facts=strix,
            engine_id=ENGINE_ID,
            lane=LANE,
            root=store.packages,
        )
    assert conflict.value.code == "operation_id_conflict"

    # Pre-flip cancellation during download cleans up partial staging and keeps build_1 active!
    archive_url = f"{STORE}{ENGINE_ID}/{LANE}/{large_build}/engine.tar.gz"
    download_started = threading.Event()
    release_download = threading.Event()
    store.on_request[archive_url] = download_started
    store.allow_request[archive_url] = release_download

    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(
            service.run_operation,
            operation_id="op-cancel-dl",
            node_id="node-a",
            kind="update",
            facts=strix,
            engine_id=ENGINE_ID,
            lane=LANE,
            target_build=large_build,
            trust_client=store.trust,
            index_client=store.index,
            transport=store.transport,
            store_url=STORE,
            root=store.packages,
            platform_name=PLATFORM,
            now=store.now,
        )
        assert download_started.wait(timeout=5.0)
        service.cancel_operation("op-cancel-dl")
        release_download.set()
        cancelled_op = future.result(timeout=10.0)

    store.on_request.pop(archive_url, None)
    store.allow_request.pop(archive_url, None)
    assert cancelled_op.phase == "cancelled"
    assert cancelled_op.error_code == "install_cancelled"
    assert cancelled_op.committed_active_build is None
    assert (
        active_engine_generation(ENGINE_ID, LANE, root=store.packages) == store.build_1
    )
    assert installed_engine_generations(ENGINE_ID, LANE, root=store.packages) == (
        store.build_1,
    )
    lane_entries = [p.name for p in (store.packages / ENGINE_ID / LANE).iterdir()]
    assert not any(name.startswith(".staging-") for name in lane_entries)

    # Late cancellation AT OR AFTER the atomic activation pointer flip preserves committed_active_build!
    after_flip_called = False

    def _cancel_after_flip() -> None:
        nonlocal after_flip_called
        after_flip_called = True
        service.cancel_operation("op-cancel-late")

    committed_op = service.run_operation(
        operation_id="op-cancel-late",
        node_id="node-a",
        kind="update",
        facts=strix,
        engine_id=ENGINE_ID,
        lane=LANE,
        target_build=large_build,
        trust_client=store.trust,
        index_client=store.index,
        transport=store.transport,
        store_url=STORE,
        root=store.packages,
        platform_name=PLATFORM,
        now=store.now,
        after_flip_hook=_cancel_after_flip,
    )
    assert after_flip_called is True
    assert committed_op.phase == "completed"
    assert committed_op.committed_active_build == large_build
    assert active_engine_generation(ENGINE_ID, LANE, root=store.packages) == large_build
    assert (
        rollback_engine_generation(ENGINE_ID, LANE, root=store.packages)
        == store.build_1
    )

    # Running-instance protection refuses removing in-use rollback generation (store.build_1).
    in_use_rm = service.run_operation(
        operation_id="op-rm-in-use",
        node_id="node-a",
        kind="remove",
        facts=strix,
        engine_id=ENGINE_ID,
        lane=LANE,
        target_build=store.build_1,
        builds_in_use=frozenset({store.build_1}),
        root=store.packages,
    )
    assert in_use_rm.phase == "failed"
    assert in_use_rm.error_code == "generation_in_use"

    # 4 entries fit in max_operations=4; adding a 5th evicts the oldest terminal ("op-progress").
    assert service.get_operation("op-progress") is not None
    fifth = service.run_operation(
        operation_id="op-refresh-5",
        node_id="node-a",
        kind="refresh",
        facts=strix,
        offline=True,
        trust_client=store.trust,
        index_client=store.index,
        now=store.now,
    )
    assert fifth.phase == "completed"
    assert service.get_operation("op-progress") is None
    assert service.get_operation("op-rm-in-use") is not None
    assert service.get_operation("op-refresh-5") is not None


def test_per_lane_serialization_and_startup_reconciliation(
    tmp_path: Path, strix: NodeFacts
) -> None:
    """Per-(engine_id, lane) lock serializes same-lane mutations; startup reconciles leftovers."""
    packages = tmp_path / "packages"
    first = install_test_package(tmp_path, packages, generation=1)
    second = install_test_package(tmp_path, packages, generation=2, activate=False)
    service = EngineUpdateService()

    in_first_flip = threading.Event()
    allow_first_flip = threading.Event()
    execution_order: list[str] = []

    def _first_hook() -> None:
        execution_order.append("first-enter")
        in_first_flip.set()
        allow_first_flip.wait(timeout=5.0)
        execution_order.append("first-exit")

    def _second_hook() -> None:
        execution_order.append("second-enter")

    with ThreadPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(
            service.run_operation,
            operation_id="ser-1",
            node_id="node-a",
            kind="activate",
            facts=strix,
            engine_id=ENGINE_ID,
            lane=LANE,
            target_build=second.digest,
            root=packages,
            before_flip_hook=_first_hook,
        )
        assert in_first_flip.wait(timeout=5.0)
        f2 = pool.submit(
            service.run_operation,
            operation_id="ser-2",
            node_id="node-a",
            kind="rollback",
            facts=strix,
            engine_id=ENGINE_ID,
            lane=LANE,
            expected_active_build=second.digest,
            root=packages,
            before_flip_hook=_second_hook,
        )
        time.sleep(0.05)
        # Second operation on the same lane cannot enter flip while first holds lane lock.
        assert execution_order == ["first-enter"]
        allow_first_flip.set()
        r1 = f1.result(timeout=10.0)
        r2 = f2.result(timeout=10.0)

    assert r1.phase == "completed" and r1.committed_active_build == second.digest
    assert r2.phase == "completed" and r2.committed_active_build == first.digest
    assert execution_order == ["first-enter", "first-exit", "second-enter"]

    # Simulate crash leftovers + damaged active generation with intact previous (second.digest).
    lane_dir = packages / ENGINE_ID / LANE
    (lane_dir / ".staging-deadbeef-123456" / "dl").mkdir(parents=True)
    (lane_dir / ".removing-deadbeef-654321").mkdir(parents=True)
    (lane_dir / ".active.json.deadbeef").write_text("partial", encoding="utf-8")
    first.adapter.unlink()  # Damage active generation (first), while previous (second) is intact!

    repaired = reconcile_engine_installations(root=packages)
    assert repaired == 1
    assert not any(
        p.name.startswith((".staging-", ".removing-", ".active.json."))
        for p in lane_dir.iterdir()
    )
    # Reconciler restored active pointer to intact previous build (second.digest)!
    assert active_engine_generation(ENGINE_ID, LANE, root=packages) == second.digest
    assert rollback_engine_generation(ENGINE_ID, LANE, root=packages) is None
    assert read_engine_package_inventory(root=packages).builds == {TAG: second.digest}


def test_constrain_resources_to_pins_for_offered_and_active_lanes(
    store: _UpdateStore, strix: NodeFacts, monkeypatch: pytest.MonkeyPatch
) -> None:
    """constrain_resources_to_pins narrows offered and multi-build lanes to the pinned digest."""
    build_1 = store.build_1
    build_2 = store.publish_package(generation=2, version="1.4.0")
    refresh_engine_discovery(
        offline=False,
        trust_client=store.trust,
        index_client=store.index,
        now=store.now,
    )
    entries = {
        build_1: next(
            e
            for e in store.index.kept(
                store.trust.last_known_good(now=store.now), now=store.now
            ).claims.entries
            if e.manifest_digest == build_1
        ),
        build_2: next(
            e
            for e in store.index.kept(
                store.trust.last_known_good(now=store.now), now=store.now
            ).claims.entries
            if e.manifest_digest == build_2
        ),
    }

    def _lookup_published(digest: str) -> EngineIndexEntry | None:
        return entries.get(digest)

    monkeypatch.setattr(
        "skulk.engines.on_demand.published_engine_package",
        _lookup_published,
    )

    offers = engine_package_offers(
        strix,
        environ={},
        trust_client=store.trust,
        index_client=store.index,
        platform_name=PLATFORM,
        now=store.now,
    )
    recs = recommended_engine_packages(
        strix,
        environ={},
        trust_client=store.trust,
        index_client=store.index,
        platform_name=PLATFORM,
        now=store.now,
    )
    resources = NodeResources(
        backends=frozenset({TAG}),
        on_demand_backends=frozenset({TAG}),
        installable_engine_builds={TAG: build_2},
        engine_packages=with_available_engine_updates((), offers, recs),
    )
    pin = EnginePackagePin(
        node_id=NodeId("node-a"),
        engine_id=ENGINE_ID,
        lane=LANE,
        revision=1,
        pinned_build=build_1,
    )
    # A controller cannot fill a remote pin from its own cache.
    assert TAG not in constrain_resources_to_pins(resources, {pin.slot: pin}).backends
    monkeypatch.setattr(
        "skulk.engines.offer_store.EngineIndexClient", lambda: store.index
    )
    monkeypatch.setattr(
        "skulk.engines.offer_store.engine_trust_client", lambda: store.trust
    )
    monkeypatch.setattr("skulk.engines.on_demand.current_platform", lambda: PLATFORM)
    constrained = constrain_resources_to_pins(
        resources, {pin.slot: pin}, root=store.packages, facts=strix
    )
    assert constrained.installable_engine_builds[TAG] == build_1
    (pkg,) = constrained.engine_packages
    assert pkg.build == build_1
    assert pkg.pinned_build == build_1
    assert pkg.pin_revision == 1
    assert pkg.available_build == build_2
    assert pkg.update_available is True


def test_concurrent_change_engine_package_enforces_expected_active_build_atomically(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two concurrent change_engine_package calls with expected_active_build=A serialize under the lane lock."""
    import skulk.engines.actions as actions_module

    packages = tmp_path / "packages"
    build_a = install_test_package(tmp_path, packages, generation=1, activate=True)
    build_b = install_test_package(tmp_path, packages, generation=2, activate=False)
    build_c = install_test_package(tmp_path, packages, generation=3, activate=False)

    real_require_runnable = actions_module._require_runnable  # pyright: ignore[reportPrivateUsage]
    precheck_barrier = threading.Barrier(2)

    def _synchronized_require_runnable(
        installed: InstalledEngine,
        engine_id: str,
        lane: EngineLane,
        *,
        trust_client: StoreTrustClient | None = None,
    ) -> None:
        real_require_runnable(installed, engine_id, lane, trust_client=trust_client)
        # Release both threads only AFTER both passed any pre-lock checks while A is active!
        precheck_barrier.wait(timeout=5.0)

    monkeypatch.setattr(
        actions_module, "_require_runnable", _synchronized_require_runnable
    )

    outcomes: list[tuple[str, str | None, str | None]] = []
    outcomes_lock = threading.Lock()

    def _attempt(target_digest: str) -> None:
        try:
            committed = change_engine_package(
                ENGINE_ID,
                LANE,
                "activate",
                target_digest,
                builds_in_use=frozenset(),
                root=packages,
                expected_active_build=build_a.digest,
            )
            with outcomes_lock:
                outcomes.append((target_digest, committed, None))
        except EngineActionRefusedError as refused:
            with outcomes_lock:
                outcomes.append((target_digest, None, refused.code))

    t1 = threading.Thread(target=_attempt, args=(build_b.digest,))
    t2 = threading.Thread(target=_attempt, args=(build_c.digest,))
    t1.start()
    t2.start()
    t1.join(timeout=10.0)
    t2.join(timeout=10.0)

    assert len(outcomes) == 2
    succeeded = [item for item in outcomes if item[2] is None]
    refused = [item for item in outcomes if item[2] is not None]
    assert len(succeeded) == 1
    assert len(refused) == 1
    winner_target, winner_committed, _ = succeeded[0]
    _, _, refusal_code = refused[0]
    assert winner_committed == winner_target
    assert refusal_code == "active_build_changed"
    assert active_engine_generation(ENGINE_ID, LANE, root=packages) == winner_target
    assert rollback_engine_generation(ENGINE_ID, LANE, root=packages) == build_a.digest
