# pyright: reportPrivateUsage=false
"""Fabric-native node artifact availability and registry projection tests."""

from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import MethodType
from typing import cast

import anyio
import pytest

import skulk.api.main as api_main
import skulk.main as skulk_main
import skulk.store.artifact_inventory as artifact_inventory
from skulk.api.main import API
from skulk.api.types.api import ReconciliationStatus
from skulk.main import Node
from skulk.routing.router import Router
from skulk.shared.models.model_cards import ModelCard, ModelId, ModelTask
from skulk.shared.topology import Topology
from skulk.shared.types.artifact_inventory import (
    ARTIFACT_INVENTORY_STALE_SECONDS,
    NodeArtifactAvailability,
    NodeArtifactInventory,
)
from skulk.shared.types.common import NodeId
from skulk.shared.types.events import (
    IndexedEvent,
    ModelTrustApprovalChanged,
    StagedModelEvicted,
    StateSnapshotHydrated,
)
from skulk.shared.types.memory import Memory
from skulk.shared.types.state import State
from skulk.shared.types.telemetry import NodeTelemetry, TelemetryView
from skulk.store.config import (
    ModelStoreConfig,
    SkulkConfig,
    StagingNodeConfig,
    load_skulk_config,
)
from skulk.store.installed_cards import (
    InstalledCardRecord,
    VerifiedDetachedInstalledCardCache,
    build_installed_card_record,
    read_installed_card,
    write_installed_card,
)
from skulk.store.model_store_client import ModelStoreClient
from skulk.utils.channels import channel


class _RecordingTelemetrySender:
    """Minimal telemetry sender used by projection and publication tests."""

    def __init__(self) -> None:
        self.messages: list[NodeTelemetry] = []

    async def send(self, item: NodeTelemetry) -> None:
        """Record one offered telemetry message."""

        self.messages.append(item)


class _RecordingRouter:
    """Expose one stable sender through the node's router-shaped surface."""

    def __init__(self, sender: _RecordingTelemetrySender) -> None:
        self.sender = sender

    def telemetry_sender(self) -> _RecordingTelemetrySender:
        """Return the sender used by the node-owned publisher."""

        return self.sender


def _publisher_node(sender: _RecordingTelemetrySender) -> Node:
    """Build the node fields required by inventory publication tests."""

    node = object.__new__(Node)
    node.router = cast(Router, cast(object, _RecordingRouter(sender)))
    node.node_id = NodeId("cache-node")
    node.worker = None
    node.api = None
    node.master = None
    node.skulk_config = None
    node.store_client = None
    node._artifact_inventory_detached_cache = VerifiedDetachedInstalledCardCache()
    (
        node._artifact_inventory_trigger_sender,
        node._artifact_inventory_trigger_receiver,
    ) = channel[None](1)
    return node


def _model_card() -> ModelCard:
    """Return a minimal signed-generation-shaped card for filesystem scans."""

    return ModelCard(
        model_id=ModelId("org/model"),
        storage_size=Memory.from_mb(1),
        n_layers=1,
        hidden_size=1,
        supports_tensor=False,
        tasks=[ModelTask.TextGeneration],
        source_revision="a" * 40,
        registry_card_id=f"card_{'a' * 52}",
        registry_snapshot_id="snapshot_1_test",
        registry_provenance="foxlight",
    )


def _write_artifact(root: Path, card: ModelCard) -> InstalledCardRecord:
    """Create one complete installed artifact beneath a test root."""

    artifact = root / "org--model"
    artifact.mkdir(parents=True)
    (artifact / "model.safetensors").write_bytes(b"weights")
    (artifact / ".skulk-source-revision").write_text(f"{'a' * 40}\n")
    record = build_installed_card_record(artifact, card)
    write_installed_card(artifact, record)
    return record


def _inventory(
    identity: str,
    *,
    store_host: bool = False,
    truncated: bool = False,
    in_use: bool = False,
) -> NodeArtifactInventory:
    """Build one compact availability reading for projection tests."""

    return NodeArtifactInventory(
        artifacts=[
            NodeArtifactAvailability(
                model_id="org/model",
                installed_identity=identity,
                size_bytes=1024,
                last_used_epoch_seconds=42,
                in_use=in_use,
                manifest_complete=True,
            ),
        ],
        store_host=store_host,
        truncated=truncated,
    )


def _projection_api(*node_ids: str) -> API:
    """Build only the API state required by the inventory projection."""

    local_node = NodeId(node_ids[0])
    topology = Topology()
    for node_id in node_ids:
        topology.add_node(NodeId(node_id))
    api = object.__new__(API)
    api.node_id = local_node
    api.state = State().model_copy(update={"topology": topology})
    api._telemetry_view = TelemetryView()
    api._telemetry_sender = _RecordingTelemetrySender()
    api._artifact_inventory_expected_since = {}
    api._artifact_inventory_nodes_seen = set()
    return api


def _apply_inventory(
    api: API,
    node_id: str,
    inventory: NodeArtifactInventory,
    *,
    age_seconds: float = 0,
) -> None:
    """Apply one reading with a deterministic local receipt age."""

    api._telemetry_view.apply(
        NodeTelemetry(node_id=NodeId(node_id), info=inventory),
        received_at=datetime.now(tz=timezone.utc) - timedelta(seconds=age_seconds),
    )


def test_registry_inventory_is_current_only_when_every_node_is_fresh() -> None:
    """Complete fresh readings establish a current fleet-wide location set."""

    api = _projection_api("node-a", "node-b")
    _apply_inventory(api, "node-a", _inventory("generation", store_host=True))
    _apply_inventory(api, "node-b", _inventory("generation", in_use=True))

    status, locations, store_hosts = api._cache_inventory_projection()

    assert status.state == "current"
    assert status.observed_nodes == 2
    assert status.expected_nodes == 2
    assert status.store_nodes == ["node-a"]
    assert {location.node_id for location in locations["generation"]} == {
        "node-a",
        "node-b",
    }
    assert store_hosts == (NodeId("node-a"),)


def test_healthy_api_nodes_project_the_same_location_set() -> None:
    """Every API derives availability from the same fabric telemetry truth."""

    apis = (
        _projection_api("node-a", "node-b"),
        _projection_api("node-b", "node-a"),
    )
    for api in apis:
        _apply_inventory(api, "node-a", _inventory("generation", store_host=True))
        _apply_inventory(api, "node-b", _inventory("generation", in_use=True))

    projections = [api._cache_inventory_projection() for api in apis]

    assert projections[0][0] == projections[1][0]
    assert projections[0][1] == projections[1][1]
    assert projections[0][2] == projections[1][2]


def test_registry_inventory_syncs_while_a_new_node_has_not_published() -> None:
    """Initial convergence is not mislabeled as degraded truth."""

    api = _projection_api("node-a", "node-b")
    _apply_inventory(api, "node-a", _inventory("generation"))

    status, locations, _store_hosts = api._cache_inventory_projection()

    assert status.state == "syncing"
    assert status.observed_nodes == 1
    assert [location.node_id for location in locations["generation"]] == ["node-a"]


def test_registry_inventory_treats_a_rejoined_node_as_new_convergence() -> None:
    """Membership pruning forgets prior publication history for a later rejoin."""

    api = _projection_api("node-a", "node-b")
    _apply_inventory(api, "node-a", _inventory("generation"))
    _apply_inventory(api, "node-b", _inventory("generation"))
    assert api._cache_inventory_projection()[0].state == "current"

    local_only = Topology()
    local_only.add_node(NodeId("node-a"))
    api.state = api.state.model_copy(update={"topology": local_only})
    api._telemetry_view.prune(NodeId("node-b"))
    assert api._cache_inventory_projection()[0].state == "current"

    rejoined = Topology()
    rejoined.add_node(NodeId("node-a"))
    rejoined.add_node(NodeId("node-b"))
    api.state = api.state.model_copy(update={"topology": rejoined})

    assert api._cache_inventory_projection()[0].state == "syncing"


def test_registry_inventory_keeps_stale_locations_as_degraded_partial_truth() -> None:
    """Staleness changes confidence without erasing the last known location."""

    api = _projection_api("node-a", "node-b")
    _apply_inventory(
        api,
        "node-a",
        _inventory("generation", store_host=True),
        age_seconds=ARTIFACT_INVENTORY_STALE_SECONDS + 1,
    )
    _apply_inventory(api, "node-b", _inventory("generation"))

    status, locations, store_hosts = api._cache_inventory_projection()

    assert status.state == "degraded"
    assert status.observed_nodes == 2
    assert {location.node_id for location in locations["generation"]} == {
        "node-a",
        "node-b",
    }
    assert store_hosts == (NodeId("node-a"),)


def test_registry_inventory_marks_truncated_truth_degraded() -> None:
    """A bounded reading remains visible but can never claim completeness."""

    api = _projection_api("node-a")
    _apply_inventory(api, "node-a", _inventory("generation", truncated=True))

    status, locations, _store_hosts = api._cache_inventory_projection()

    assert status.state == "degraded"
    assert [location.node_id for location in locations["generation"]] == ["node-a"]


def test_registry_inventory_becomes_unavailable_without_any_usable_reading(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A node that never publishes cannot leave the API syncing forever."""

    api = _projection_api("node-a")
    _status, _locations, _store_hosts = api._cache_inventory_projection()
    expected_since = api._artifact_inventory_expected_since[NodeId("node-a")]
    monkeypatch.setattr(
        api_main.time,
        "monotonic",
        lambda: expected_since + ARTIFACT_INVENTORY_STALE_SECONDS + 1,
    )

    status, locations, store_hosts = api._cache_inventory_projection()

    assert status.state == "unavailable"
    assert status.observed_nodes == 0
    assert locations == {}
    assert store_hosts == ()


async def test_inventory_loop_publishes_at_startup_periodically_and_after_a_hint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The repair cadence and debounced mutation path both publish readings."""

    node = _publisher_node(_RecordingTelemetrySender())
    publications: list[int] = []

    async def record_publication(_self: Node) -> None:
        publications.append(len(publications) + 1)

    node._publish_artifact_inventory = MethodType(record_publication, node)
    monkeypatch.setattr(skulk_main, "ARTIFACT_INVENTORY_REFRESH_SECONDS", 0.02)
    monkeypatch.setattr(skulk_main, "ARTIFACT_INVENTORY_DEBOUNCE_SECONDS", 0.001)

    async with anyio.create_task_group() as task_group:
        task_group.start_soon(node._artifact_inventory_loop)
        with anyio.fail_after(0.25):
            while len(publications) < 2:
                await anyio.sleep(0.001)
        node._mark_artifact_inventory_dirty()
        with anyio.fail_after(0.25):
            while len(publications) < 3:
                await anyio.sleep(0.001)
        task_group.cancel_scope.cancel()

    assert len(publications) >= 3


async def test_inventory_loop_contains_scan_failure_and_retries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A transient filesystem failure cannot cancel the node lifetime group."""

    node = _publisher_node(_RecordingTelemetrySender())
    attempts = 0
    recovered = anyio.Event()

    async def fail_then_publish(_self: Node) -> None:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise OSError("temporary model root failure")
        recovered.set()

    node._publish_artifact_inventory = MethodType(fail_then_publish, node)
    monkeypatch.setattr(skulk_main, "ARTIFACT_INVENTORY_REFRESH_SECONDS", 0.01)

    async with anyio.create_task_group() as task_group:
        task_group.start_soon(node._artifact_inventory_loop)
        # This verifies recovery, not a latency SLA for exception logging under
        # a busy test host. Observe the successful retry directly instead of polling.
        with anyio.fail_after(5):
            await recovered.wait()
        task_group.cancel_scope.cancel()

    assert attempts >= 2


async def test_inventory_publisher_excludes_canonical_store_catalog(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The store host advertises its role without gossiping canonical entries."""

    store_root = tmp_path / "store"
    cache_root = tmp_path / "cache"
    store_root.mkdir()
    cache_root.mkdir()
    card = _model_card()
    _write_artifact(store_root, card)
    monkeypatch.setattr(
        artifact_inventory.shared_constants,
        "SKULK_MODELS_DIR",
        store_root,
    )
    monkeypatch.setattr(
        artifact_inventory.shared_constants,
        "SKULK_MODELS_PATH",
        (store_root,),
    )

    async def cards() -> tuple[ModelCard, ...]:
        return (card,)

    monkeypatch.setattr(skulk_main, "get_all_model_cards", cards)
    sender = _RecordingTelemetrySender()
    node = _publisher_node(sender)
    node.node_id = NodeId("store-node")
    node.skulk_config = SkulkConfig(
        model_store=ModelStoreConfig(
            store_host="store-node",
            store_path=str(store_root),
            staging=StagingNodeConfig(node_cache_path=str(cache_root)),
        )
    )
    node.store_client = ModelStoreClient(
        store_host="store-node",
        local_store_path=store_root,
    )

    await node._publish_artifact_inventory()

    assert len(sender.messages) == 1
    published = sender.messages[0].info
    assert isinstance(published, NodeArtifactInventory)
    assert published.store_host
    assert published.artifacts == []


async def test_inventory_publisher_associates_a_legacy_canonical_model(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A model only in the canonical store gets its record on the node pass.

    Telemetry still leaves canonical entries out; association does not, so
    the record does not wait for reconciliation to scan the store.
    """

    store_root = tmp_path / "store"
    cache_root = tmp_path / "cache"
    models_root = tmp_path / "models"
    for root in (store_root, cache_root, models_root):
        root.mkdir()
    card = _model_card()
    legacy = store_root / "org--model"
    legacy.mkdir()
    (legacy / "config.json").write_text("{}")
    (legacy / "model.safetensors").write_bytes(b"weights")
    monkeypatch.setattr(
        artifact_inventory.shared_constants, "SKULK_MODELS_DIR", models_root
    )
    monkeypatch.setattr(artifact_inventory.shared_constants, "SKULK_MODELS_PATH", None)

    async def cards() -> list[ModelCard]:
        return [card]

    registered: list[InstalledCardRecord] = []
    monkeypatch.setattr(skulk_main, "get_association_cards", cards)
    monkeypatch.setattr(skulk_main, "register_installed_card_record", registered.append)
    sender = _RecordingTelemetrySender()
    node = _publisher_node(sender)
    node.node_id = NodeId("store-node")
    node.skulk_config = SkulkConfig(
        model_store=ModelStoreConfig(
            store_host="store-node",
            store_path=str(store_root),
            staging=StagingNodeConfig(node_cache_path=str(cache_root)),
        )
    )
    node.store_client = ModelStoreClient(
        store_host="store-node",
        local_store_path=store_root,
    )

    await node._publish_artifact_inventory()

    assert read_installed_card(legacy) is not None
    assert [record.artifact_model_id for record in registered] == [card.model_id]
    published = sender.messages[0].info
    assert isinstance(published, NodeArtifactInventory)
    assert published.artifacts == []


async def test_node_event_tap_requests_inventory_refresh_without_an_api() -> None:
    """A no-API node still turns storage transitions into publication hints."""

    node = _publisher_node(_RecordingTelemetrySender())
    event_sender, event_receiver = channel[IndexedEvent](1)
    node.artifact_inventory_event_receiver = event_receiver

    async with anyio.create_task_group() as task_group:
        task_group.start_soon(node._observe_artifact_inventory_events)
        await event_sender.send(
            IndexedEvent(
                idx=1,
                event=StagedModelEvicted(model_id=ModelId("org/model")),
            )
        )
        with anyio.fail_after(0.25):
            await node._artifact_inventory_trigger_receiver.receive()
        task_group.cancel_scope.cancel()


async def test_store_only_node_persists_master_ordered_model_trust(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A dedicated store host converges trust from deltas and snapshots."""

    config_path = tmp_path / "skulk.yaml"
    config_path.write_text("{}\n")
    monkeypatch.setattr(skulk_main, "resolve_config_path", lambda: config_path)
    node = _publisher_node(_RecordingTelemetrySender())
    event_sender, event_receiver = channel[IndexedEvent](4)
    node.artifact_inventory_event_receiver = event_receiver
    first_identity = "card_" + ("a" * 52)
    second_identity = "card_" + ("b" * 52)

    async with anyio.create_task_group() as task_group:
        task_group.start_soon(node._observe_artifact_inventory_events)
        await event_sender.send(
            IndexedEvent(
                idx=1,
                event=ModelTrustApprovalChanged(
                    trust_identity=first_identity,
                    approved=True,
                ),
            )
        )
        snapshot = State(model_trust_approved_remote_code_identities=(second_identity,))
        await event_sender.send(
            IndexedEvent(idx=2, event=StateSnapshotHydrated(state=snapshot))
        )
        with anyio.fail_after(0.25):
            while True:
                persisted_config = load_skulk_config(config_path)
                persisted_trust = (
                    persisted_config.model_trust
                    if persisted_config is not None
                    else None
                )
                if (
                    persisted_trust is not None
                    and persisted_trust.approved_remote_code_identities
                    == [second_identity]
                ):
                    break
                await anyio.sleep(0)
        task_group.cancel_scope.cancel()

    assert node.skulk_config is not None
    assert node.skulk_config.model_trust is not None
    assert node.skulk_config.model_trust.approved_remote_code_identities == [
        second_identity
    ]


async def test_store_only_trust_persistence_failure_keeps_event_tap_alive(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A local config failure cannot stop later store-only trust events."""

    attempts: list[tuple[str, ...]] = []

    def fail_persistence(_path: Path, approvals: set[str]) -> SkulkConfig:
        attempts.append(tuple(sorted(approvals)))
        raise OSError("read-only config")

    monkeypatch.setattr(skulk_main, "persist_model_trust_config", fail_persistence)
    node = _publisher_node(_RecordingTelemetrySender())
    event_sender, event_receiver = channel[IndexedEvent](2)
    node.artifact_inventory_event_receiver = event_receiver
    first_identity = "card_" + ("a" * 52)
    second_identity = "card_" + ("b" * 52)

    async with anyio.create_task_group() as task_group:
        task_group.start_soon(node._observe_artifact_inventory_events)
        for idx, identity in enumerate((first_identity, second_identity), start=1):
            await event_sender.send(
                IndexedEvent(
                    idx=idx,
                    event=ModelTrustApprovalChanged(
                        trust_identity=identity,
                        approved=True,
                    ),
                )
            )
        with anyio.fail_after(0.25):
            while len(attempts) != 2:
                await anyio.sleep(0)
        task_group.cancel_scope.cancel()

    assert attempts == [(first_identity,), (first_identity, second_identity)]


async def test_registry_synthesizes_store_local_and_keeps_node_cache_distinct(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Canonical locality is synthesized while cache locations come from telemetry."""

    store_root = tmp_path / "store"
    store_root.mkdir()
    card = _model_card()
    record = _write_artifact(store_root, card)
    registry_entry: dict[str, object] = {
        "model_id": str(card.model_id),
        "store_path": "org--model",
        "files": ["model.safetensors"],
        "downloaded_at": "2026-08-11T12:00:00+00:00",
        "total_bytes": 7,
        "source_revision": card.source_revision,
        "source_repository": None,
        "repo_has_projector": None,
        "installed_card": record.model_dump(mode="json"),
    }
    client = ModelStoreClient(
        store_host="store-node",
        local_store_path=store_root,
    )

    async def fetch_registry() -> list[dict[str, object]]:
        return [registry_entry]

    async def cards() -> tuple[ModelCard, ...]:
        return (card,)

    def current_card(_model_id: ModelId) -> ModelCard:
        return card

    def current_card_id(_model_id: ModelId) -> str | None:
        return card.registry_card_id

    monkeypatch.setattr(client, "fetch_registry", fetch_registry)
    monkeypatch.setattr(api_main, "get_all_model_cards", cards)
    monkeypatch.setattr(api_main, "get_current_registry_card", current_card)
    monkeypatch.setattr(
        api_main,
        "get_current_registry_card_id",
        current_card_id,
    )
    api = _projection_api("store-node", "worker-node")
    api._store_client = client
    api._reconciliation_status = ReconciliationStatus()
    _apply_inventory(
        api,
        "store-node",
        NodeArtifactInventory(artifacts=[], store_host=True, truncated=False),
    )
    _apply_inventory(
        api,
        "worker-node",
        NodeArtifactInventory(
            artifacts=[
                NodeArtifactAvailability(
                    model_id=str(card.model_id),
                    installed_identity=record.installed_identity,
                    size_bytes=7,
                    last_used_epoch_seconds=42,
                    in_use=True,
                    manifest_complete=True,
                )
            ],
            store_host=False,
            truncated=False,
        ),
    )

    response = await api.get_store_registry()

    assert response.cache_inventory.state == "current"
    locations = response.entries[0].cached_on_nodes
    assert {
        (location.node_id, location.location_kind, location.in_use)
        for location in locations
    } == {
        ("store-node", "store_local", False),
        ("worker-node", "node_cache", True),
    }


async def test_registry_reports_store_node_for_unresolved_legacy_entry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Canonical locality remains additive before a legacy entry gains a card."""

    store_root = tmp_path / "store"
    store_root.mkdir()
    card = _model_card()
    registry_entry: dict[str, object] = {
        "model_id": str(card.model_id),
        "store_path": "org--model",
        "files": ["model.safetensors"],
        "downloaded_at": "2026-08-11T12:00:00+00:00",
        "total_bytes": 7,
        "source_revision": None,
        "source_repository": None,
        "repo_has_projector": None,
        "installed_card": None,
    }
    client = ModelStoreClient(
        store_host="store-node",
        local_store_path=store_root,
    )

    async def fetch_registry() -> list[dict[str, object]]:
        return [registry_entry]

    async def cards() -> tuple[ModelCard, ...]:
        return ()

    def current_card(_model_id: ModelId) -> ModelCard | None:
        return None

    def current_card_id(_model_id: ModelId) -> str | None:
        return None

    monkeypatch.setattr(client, "fetch_registry", fetch_registry)
    monkeypatch.setattr(api_main, "get_all_model_cards", cards)
    monkeypatch.setattr(api_main, "get_current_registry_card", current_card)
    monkeypatch.setattr(api_main, "get_current_registry_card_id", current_card_id)
    api = _projection_api("store-node")
    api._store_client = client
    api._reconciliation_status = ReconciliationStatus()
    _apply_inventory(
        api,
        "store-node",
        NodeArtifactInventory(artifacts=[], store_host=True, truncated=False),
    )

    response = await api.get_store_registry()

    assert response.cache_inventory.state == "current"
    assert response.cache_inventory.store_nodes == ["store-node"]
    assert response.entries[0].cached_on_nodes == []


class _RegistryStoreClient:
    """A model store client whose registry answers, then fails."""

    def __init__(self, entries: list[dict[str, object]]) -> None:
        self.entries = entries
        self.fail = False

    async def fetch_registry(
        self, *, raise_on_error: bool = False
    ) -> list[dict[str, object]]:
        assert raise_on_error
        if self.fail:
            raise OSError("store unreachable")
        return self.entries


async def test_node_follows_the_generation_the_store_holds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each inventory pass learns the store's generations; a failed read keeps them."""
    from skulk.store.installed_cards import build_installed_card_record

    card = ModelCard(
        model_id=ModelId("org/updated"),
        storage_size=Memory.from_mb(1),
        n_layers=1,
        hidden_size=1,
        supports_tensor=False,
        tasks=[ModelTask.TextGeneration],
        registry_card_id=f"card_{'a' * 52}",
        source_revision="a" * 40,
    )
    artifact = tmp_path / "store-copy"
    artifact.mkdir()
    (artifact / "model.safetensors").write_bytes(b"weights")
    (artifact / ".skulk-source-revision").write_text(f"{card.source_revision}\n")
    record = build_installed_card_record(artifact, card).model_copy(
        update={"verification": "registry_verified"}
    )
    client = _RegistryStoreClient(
        [
            {
                "model_id": str(card.model_id),
                "installed_card": record.model_dump(mode="json"),
            }
        ]
    )
    recorded: list[dict[ModelId, InstalledCardRecord]] = []

    def remember(records: dict[ModelId, InstalledCardRecord]) -> None:
        recorded.append(dict(records))

    monkeypatch.setattr(skulk_main, "record_store_installed_cards", remember)
    node = object.__new__(Node)
    node.store_client = cast(ModelStoreClient, cast(object, client))

    await node._refresh_store_installed_cards()
    client.fail = True
    await node._refresh_store_installed_cards()

    assert recorded == [{card.model_id: record}]


async def test_a_node_with_the_store_turned_off_follows_no_store_generation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed read keeps the store's last answer; a store turned off clears it."""
    models = tmp_path / "models"
    models.mkdir()
    monkeypatch.setattr(artifact_inventory.shared_constants, "SKULK_MODELS_DIR", models)
    monkeypatch.setattr(artifact_inventory.shared_constants, "SKULK_MODELS_PATH", None)

    async def cards() -> tuple[ModelCard, ...]:
        return ()

    recorded: list[dict[ModelId, InstalledCardRecord]] = []

    def remember(records: dict[ModelId, InstalledCardRecord]) -> None:
        recorded.append(dict(records))

    monkeypatch.setattr(skulk_main, "get_all_model_cards", cards)
    monkeypatch.setattr(skulk_main, "get_association_cards", cards)
    monkeypatch.setattr(skulk_main, "record_store_installed_cards", remember)
    node = _publisher_node(_RecordingTelemetrySender())

    await node._publish_artifact_inventory()

    assert recorded == [{}]
