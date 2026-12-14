# pyright: reportPrivateUsage=false
"""Cluster model listings project authoritative installed-card state."""

import asyncio
from pathlib import Path
from typing import cast

import pytest
from fastapi import FastAPI, HTTPException
from httpx import ASGITransport, AsyncClient

import skulk.api.main as api_main
from skulk.api.inference_gateway import ChatCatalog, ChatModel
from skulk.api.main import API
from skulk.api.types.api import (
    CachedArtifactLocation,
    CacheInventoryStatus,
    ReconciliationStatus,
)
from skulk.shared.models.memory_estimate import estimate_shard_footprint
from skulk.shared.models.model_cards import (
    ModelCard,
    ModelTask,
    VisionCardConfig,
    authorized_model_card_digest,
)
from skulk.shared.models.registry import RegistryCapabilityClaim
from skulk.shared.types.common import ModelId, NodeId
from skulk.shared.types.memory import Memory
from skulk.store.installed_cards import (
    InstalledCardRecord,
    build_installed_card_record,
)
from skulk.store.model_store_client import ModelStoreClient


@pytest.fixture(autouse=True)
def store_reads_passed_to_the_catalog(
    monkeypatch: pytest.MonkeyPatch,
) -> list[dict[ModelId, InstalledCardRecord]]:
    """Capture what the API hands to the process catalog instead of applying it.

    The catalog is process state shared by every test; a store read in one
    test must not change which card another test's catalog holds.
    """
    passed: list[dict[ModelId, InstalledCardRecord]] = []

    def remember(records: dict[ModelId, InstalledCardRecord]) -> None:
        passed.append(dict(records))

    monkeypatch.setattr(api_main, "record_store_installed_cards", remember)
    return passed


class _RegistryStoreClient:
    """Minimal store client returning a controlled registry snapshot."""

    def __init__(self, entries: list[dict[str, object]]) -> None:
        """Retain the entries returned by ``fetch_registry``."""

        self.entries = entries
        self.fetch_count = 0
        self.block = False

    async def fetch_registry(
        self,
        *,
        raise_on_error: bool = False,
    ) -> list[dict[str, object]]:
        """Return one synthetic authoritative-store snapshot."""

        del raise_on_error
        self.fetch_count += 1
        if self.block:
            await asyncio.Event().wait()
        return self.entries


def _card(identity_character: str) -> ModelCard:
    """Create one immutable signed card for the projection tests."""

    return ModelCard(
        model_id=ModelId("example/model@q4"),
        storage_size=Memory.from_mb(1),
        n_layers=1,
        hidden_size=1,
        supports_tensor=False,
        tasks=[ModelTask.TextGeneration],
        source_revision=identity_character * 40,
        registry_card_id=f"card_{identity_character * 52}",
        registry_snapshot_id="snapshot_test",
        registry_provenance="foxlight",
        quantization="Q4_K_M",
    )


def _installed_record(tmp_path: Path, card: ModelCard) -> InstalledCardRecord:
    """Build a revision-verified installed record for ``card``."""

    assert card.registry_card_id is not None
    artifact = tmp_path / card.registry_card_id
    artifact.mkdir()
    (artifact / "model.gguf").write_bytes(b"weights")
    assert card.source_revision is not None
    (artifact / ".skulk-source-revision").write_text(
        f"{card.source_revision}\n",
        encoding="utf-8",
    )
    return build_installed_card_record(artifact, card, artifact_format="gguf")


def _custom_installed_record(tmp_path: Path) -> InstalledCardRecord:
    """Build a custom installed record sharing the registry test alias."""

    card = ModelCard(
        model_id=ModelId("example/model@q4"),
        storage_size=Memory.from_mb(1),
        n_layers=1,
        hidden_size=1,
        supports_tensor=False,
        tasks=[ModelTask.TextGeneration],
        is_custom=True,
        quantization="operator",
    )
    artifact = tmp_path / "custom"
    artifact.mkdir()
    (artifact / "config.json").write_text("{}", encoding="utf-8")
    return build_installed_card_record(artifact, card, artifact_format="custom")


def _qualification_installed_record(tmp_path: Path) -> InstalledCardRecord:
    """Build a retained artifact whose temporary card is service-owned."""

    card = ModelCard(
        model_id=ModelId("example/model@q4"),
        storage_size=Memory.from_mb(1),
        n_layers=1,
        hidden_size=1,
        supports_tensor=False,
        tasks=[ModelTask.TextGeneration],
        is_custom=True,
        qualification_only=True,
        quantization="Q4_K_M",
    )
    artifact = tmp_path / "qualification"
    artifact.mkdir()
    (artifact / "model.gguf").write_bytes(b"weights")
    return build_installed_card_record(artifact, card, artifact_format="gguf")


def _configure_model_list_test(
    monkeypatch: pytest.MonkeyPatch,
    *,
    catalog_card: ModelCard | None,
    current_registry_card_value: ModelCard | None,
    local_record: InstalledCardRecord | None,
) -> None:
    """Install deterministic catalog and local-record effects for one test."""

    async def model_cards() -> list[ModelCard]:
        return [catalog_card] if catalog_card is not None else []

    def cluster_approvals(_api: API) -> frozenset[str]:
        return frozenset()

    def intelligent_fabric_enabled(_api: API) -> bool:
        return False

    def local_record_lookup(_model_id: ModelId) -> InstalledCardRecord | None:
        return local_record

    def current_registry_card_id(_model_id: ModelId) -> str | None:
        return None

    def current_registry_card(_model_id: ModelId) -> ModelCard | None:
        return current_registry_card_value

    def model_advisories(_card: ModelCard) -> tuple[()]:
        return ()

    monkeypatch.setattr(api_main, "get_model_cards", model_cards)
    monkeypatch.setattr(api_main, "get_installed_card_record", local_record_lookup)
    monkeypatch.setattr(
        api_main,
        "get_current_registry_card_id",
        current_registry_card_id,
    )
    monkeypatch.setattr(
        api_main,
        "get_current_registry_card",
        current_registry_card,
    )
    monkeypatch.setattr(api_main, "get_model_advisories", model_advisories)
    monkeypatch.setattr(API, "_cluster_remote_code_approvals", cluster_approvals)
    monkeypatch.setattr(
        API,
        "_intelligent_fabric_enabled",
        intelligent_fabric_enabled,
    )


def _api_with_store(store_client: _RegistryStoreClient) -> API:
    """Create the minimal API state needed by the model-list projection."""

    api = object.__new__(API)
    api._extensions = None
    api._store_client = cast(ModelStoreClient, cast(object, store_client))
    api._model_list_store_records_cache = {}
    api._model_list_store_records_cached_at = 0.0
    api._model_list_store_records_lock = asyncio.Lock()
    return api


async def test_models_use_cluster_store_installed_record(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Every API node should expose the central store's active generation."""

    card = _card("a")
    record = _installed_record(tmp_path, card)
    store_client = _RegistryStoreClient(
        [
            {
                "model_id": str(card.model_id),
                "installed_card": record.model_dump(mode="json"),
            }
        ]
    )
    _configure_model_list_test(
        monkeypatch,
        catalog_card=card,
        current_registry_card_value=card,
        local_record=None,
    )
    api = _api_with_store(store_client)

    response = await api.get_models(status=None)

    assert store_client.fetch_count == 1
    assert len(response.data) == 1
    assert response.data[0].installed is True
    assert response.data[0].active_installed_identity == card.registry_card_id
    assert response.data[0].installed_verification == "registry_verified"
    assert response.data[0].update_available is False


async def test_a_store_read_reaches_the_catalog_only_when_it_succeeds(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    store_reads_passed_to_the_catalog: list[dict[ModelId, InstalledCardRecord]],
) -> None:
    """The node places with the store's card as soon as its API has read it.

    A read that fails or times out hands nothing on, so the catalog keeps the
    store's last answer.
    """

    card = _card("a")
    record = _installed_record(tmp_path, card)
    store_client = _RegistryStoreClient(
        [
            {
                "model_id": str(card.model_id),
                "installed_card": record.model_dump(mode="json"),
            }
        ]
    )
    _configure_model_list_test(
        monkeypatch,
        catalog_card=card,
        current_registry_card_value=card,
        local_record=None,
    )
    api = _api_with_store(store_client)

    await api.get_models(status=None)
    assert store_reads_passed_to_the_catalog == [{card.model_id: record}]

    monkeypatch.setattr(api_main, "_MODEL_LIST_STORE_FETCH_TIMEOUT_SECONDS", 0.01)
    api._model_list_store_records_cached_at = 0.0
    store_client.block = True
    await api.get_models(status=None)
    assert store_reads_passed_to_the_catalog == [{card.model_id: record}]


async def test_a_launch_reads_the_store_before_it_resolves_the_card(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    store_reads_passed_to_the_catalog: list[dict[ModelId, InstalledCardRecord]],
) -> None:
    """A launch places with the card the store holds now, not a moment ago.

    The store can take a newer signed card for an alias between two of this
    node's reads, for example through a download requested a second earlier.
    A launch that still named the older card would be refused by the store on
    every node that tried to stage it.
    """

    older, newer = _card("a"), _card("c")
    older_record = _installed_record(tmp_path, older)
    newer_record = _installed_record(tmp_path, newer)
    store_client = _RegistryStoreClient(
        [
            {
                "model_id": str(older.model_id),
                "installed_card": older_record.model_dump(mode="json"),
            }
        ]
    )
    api = _api_with_store(store_client)
    await api._cached_store_installed_records()
    assert store_reads_passed_to_the_catalog == [{older.model_id: older_record}]

    # The store takes the newer card while this node's read is still fresh
    # enough for a model listing.
    newer_entry: dict[str, object] = {
        "model_id": str(newer.model_id),
        "installed_card": newer_record.model_dump(mode="json"),
    }
    store_client.entries = [newer_entry]
    catalog_reads_at_card_load: list[int] = []

    async def catalog_card(_model_id: ModelId) -> ModelCard:
        catalog_reads_at_card_load.append(len(store_reads_passed_to_the_catalog))
        return newer

    monkeypatch.setattr(api, "_load_authorized_model_card", catalog_card)

    assert await api._load_launch_model_card(newer.model_id) == newer

    assert store_client.fetch_count == 2
    assert store_reads_passed_to_the_catalog[-1] == {newer.model_id: newer_record}
    # The catalog had the store's newer card before the launch read its card.
    assert catalog_reads_at_card_load == [2]


async def test_a_launch_is_not_blocked_by_a_store_that_does_not_answer(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    store_reads_passed_to_the_catalog: list[dict[ModelId, InstalledCardRecord]],
) -> None:
    """An unreachable store keeps the last answer and the launch goes on."""

    card = _card("a")
    record = _installed_record(tmp_path, card)
    store_client = _RegistryStoreClient(
        [
            {
                "model_id": str(card.model_id),
                "installed_card": record.model_dump(mode="json"),
            }
        ]
    )
    api = _api_with_store(store_client)
    await api._cached_store_installed_records()
    store_client.block = True
    monkeypatch.setattr(api_main, "_LAUNCH_STORE_FETCH_TIMEOUT_SECONDS", 0.01)

    async def catalog_card(_model_id: ModelId) -> ModelCard:
        return card

    monkeypatch.setattr(api, "_load_authorized_model_card", catalog_card)

    assert await api._load_launch_model_card(card.model_id) == card

    assert store_client.fetch_count == 2
    assert store_reads_passed_to_the_catalog == [{card.model_id: record}]


@pytest.mark.parametrize("local", [False, True])
@pytest.mark.parametrize("same_identity", [False, True])
@pytest.mark.parametrize("verified", [False, True])
async def test_installed_registry_metadata_refresh(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    local: bool,
    same_identity: bool,
    verified: bool,
) -> None:
    """Refresh same-artifact signed evidence without replacing installed truth."""
    installed_card = _card("a")
    record = _installed_record(tmp_path, installed_card)
    if not verified:
        (
            tmp_path / str(installed_card.registry_card_id) / ".skulk-source-revision"
        ).unlink()
        record = build_installed_card_record(
            tmp_path / str(installed_card.registry_card_id),
            installed_card,
            artifact_format="gguf",
        )
        assert record.verification == "local_legacy"
    claim = RegistryCapabilityClaim(
        capability_id="video.generate",
        scope="model",
        status="claimed",
        source="upstream_structured",
        confidence=1.0,
    )
    current = _card("a" if same_identity else "b").model_copy(
        update={
            "registry_snapshot_id": "snapshot_refreshed",
            "registry_architecture": "ExampleArchitecture",
            "registry_capability_claims": (claim,),
        }
    )
    _configure_model_list_test(
        monkeypatch,
        catalog_card=current,
        current_registry_card_value=current,
        local_record=record if local else None,
    )
    api = _api_with_store(
        _RegistryStoreClient(
            []
            if local
            else [
                {
                    "model_id": str(current.model_id),
                    "installed_card": record.model_dump(mode="json"),
                }
            ]
        )
    )
    entry = (await api.get_models(status=None)).data[0]
    expected = current if same_identity and verified else installed_card
    assert entry.registry_snapshot_id == expected.registry_snapshot_id
    assert entry.registry_architecture == expected.registry_architecture
    assert tuple(entry.capability_claims) == expected.registry_capability_claims
    assert entry.registry_card_id == installed_card.registry_card_id
    assert entry.active_installed_identity == record.installed_identity
    assert entry.installed_verification == record.verification
    assert entry.update_available is not same_identity
    assert record.model_card == installed_card
    requirements = await api.get_model_requirements(str(current.model_id))
    assert requirements.card_digest == authorized_model_card_digest(expected)


async def test_models_fall_back_to_local_installed_record(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A missing store record must not erase a usable local generation."""

    installed_card = _card("a")
    current_card = _card("b")
    local_record = _installed_record(tmp_path, installed_card)
    store_client = _RegistryStoreClient([])
    _configure_model_list_test(
        monkeypatch,
        catalog_card=current_card,
        current_registry_card_value=current_card,
        local_record=local_record,
    )
    api = _api_with_store(store_client)

    response = await api.get_models(status=None)

    assert store_client.fetch_count == 1
    assert len(response.data) == 1
    assert response.data[0].installed is True
    assert response.data[0].active_installed_identity == installed_card.registry_card_id
    assert response.data[0].installed_verification == "registry_verified"
    assert response.data[0].current_registry_identity == current_card.registry_card_id
    assert response.data[0].update_available is True


async def test_custom_card_keeps_local_installed_precedence(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A same-alias store card must not override an operator's custom card."""

    registry_card = _card("a")
    store_record = _installed_record(tmp_path, registry_card)
    local_record = _custom_installed_record(tmp_path)
    custom_card = local_record.model_card
    store_client = _RegistryStoreClient(
        [
            {
                "model_id": str(registry_card.model_id),
                "installed_card": store_record.model_dump(mode="json"),
            }
        ]
    )
    _configure_model_list_test(
        monkeypatch,
        catalog_card=custom_card,
        current_registry_card_value=registry_card,
        local_record=local_record,
    )
    api = _api_with_store(store_client)

    response = await api.get_models(status=None)

    assert response.data[0].installed is True
    assert response.data[0].active_installed_identity == local_record.installed_identity
    assert response.data[0].installed_verification == "custom"


async def test_custom_card_uses_matching_cluster_store_installation(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A store-backed custom generation must be installed across API nodes."""

    store_record = _custom_installed_record(tmp_path)
    custom_card = store_record.model_card
    store_client = _RegistryStoreClient(
        [
            {
                "model_id": str(custom_card.model_id),
                "installed_card": store_record.model_dump(mode="json"),
            }
        ]
    )
    _configure_model_list_test(
        monkeypatch,
        catalog_card=custom_card,
        current_registry_card_value=None,
        local_record=None,
    )
    api = _api_with_store(store_client)

    response = await api.get_models(status=None)

    assert len(response.data) == 1
    assert response.data[0].installed is True
    assert response.data[0].active_installed_identity == (
        store_record.installed_identity
    )
    assert response.data[0].installed_verification == "custom"


async def test_store_generation_supplies_active_metadata_and_current_update(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Active fields describe installed A while update truth identifies current B."""

    installed_card = _card("a")
    current_card = _card("b")
    store_record = _installed_record(tmp_path, installed_card)
    store_client = _RegistryStoreClient(
        [
            {
                "model_id": str(installed_card.model_id),
                "installed_card": store_record.model_dump(mode="json"),
            }
        ]
    )
    _configure_model_list_test(
        monkeypatch,
        catalog_card=current_card,
        current_registry_card_value=current_card,
        local_record=None,
    )
    api = _api_with_store(store_client)

    response = await api.get_models(status=None)

    entry = response.data[0]
    assert entry.registry_card_id == installed_card.registry_card_id
    assert entry.active_installed_identity == installed_card.registry_card_id
    assert entry.current_registry_identity == current_card.registry_card_id
    assert entry.update_available is True


async def test_store_registry_flags_an_update_for_a_custom_generation(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A generation installed under a custom card is behind the signed card.

    The store read a generation with no registry identity as current, so
    the Downloads page never offered the update that would adopt the signed
    card without moving bytes.
    """

    current_card = _card("b")
    store_record = _custom_installed_record(tmp_path)
    store_client = _RegistryStoreClient(
        [
            {
                "model_id": str(current_card.model_id),
                "store_path": "example--model",
                "total_bytes": 1024,
                "files": ["config.json"],
                "downloaded_at": "2026-09-22T00:00:00+00:00",
                "installed_card": store_record.model_dump(mode="json"),
            }
        ]
    )
    _configure_model_list_test(
        monkeypatch,
        catalog_card=current_card,
        current_registry_card_value=current_card,
        local_record=None,
    )
    api = _api_with_store(store_client)

    # No node caches, store hosts, or reconciliation in this projection: the
    # flag under test comes from the installed record against the current
    # signed card.
    def no_inventory() -> tuple[
        CacheInventoryStatus,
        dict[str, list[CachedArtifactLocation]],
        tuple[NodeId, ...],
    ]:
        return (
            CacheInventoryStatus(
                state="current", observed_nodes=0, expected_nodes=0, store_nodes=[]
            ),
            {},
            (),
        )

    monkeypatch.setattr(api, "_cache_inventory_projection", no_inventory)
    monkeypatch.setattr(
        api, "_reconciliation_status", ReconciliationStatus(), raising=False
    )

    response = await api.get_store_registry()

    entry = response.entries[0]
    assert entry.current_registry_identity == current_card.registry_card_id
    assert entry.update_available is True
    assert entry.installed_not_current is True


async def test_store_only_installed_card_remains_in_model_list(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Registry removal must not hide a complete installed generation."""

    installed_card = _card("a")
    store_record = _installed_record(tmp_path, installed_card)
    store_client = _RegistryStoreClient(
        [
            {
                "model_id": str(installed_card.model_id),
                "installed_card": store_record.model_dump(mode="json"),
            }
        ]
    )
    _configure_model_list_test(
        monkeypatch,
        catalog_card=None,
        current_registry_card_value=None,
        local_record=None,
    )
    api = _api_with_store(store_client)

    response = await api.get_models(status=None)

    assert len(response.data) == 1
    assert response.data[0].id == str(installed_card.model_id)
    assert response.data[0].installed is True
    assert response.data[0].current_registry_identity is None
    assert response.data[0].update_available is False


async def test_store_only_qualification_card_stays_out_of_model_list(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Retained qualification bytes must not expose their temporary card."""

    store_record = _qualification_installed_record(tmp_path)
    store_client = _RegistryStoreClient(
        [
            {
                "model_id": str(store_record.artifact_model_id),
                "installed_card": store_record.model_dump(mode="json"),
            }
        ]
    )
    _configure_model_list_test(
        monkeypatch,
        catalog_card=None,
        current_registry_card_value=None,
        local_record=None,
    )
    api = _api_with_store(store_client)

    response = await api.get_models(status=None)

    assert response.data == []


async def test_store_qualification_card_cannot_override_signed_catalog_card(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A retained temporary record cannot replace a same-alias signed card."""

    catalog_card = _card("a")
    store_record = _qualification_installed_record(tmp_path)
    store_client = _RegistryStoreClient(
        [
            {
                "model_id": str(store_record.artifact_model_id),
                "installed_card": store_record.model_dump(mode="json"),
            }
        ]
    )
    _configure_model_list_test(
        monkeypatch,
        catalog_card=catalog_card,
        current_registry_card_value=catalog_card,
        local_record=None,
    )
    api = _api_with_store(store_client)

    response = await api.get_models(status=None)

    assert len(response.data) == 1
    assert response.data[0].registry_card_id == catalog_card.registry_card_id
    assert response.data[0].catalog_source == "registry"
    assert response.data[0].installed is False


async def test_local_qualification_card_cannot_override_signed_catalog_card(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A retained node-local temporary record cannot replace signed truth."""

    catalog_card = _card("a")
    local_record = _qualification_installed_record(tmp_path)
    _configure_model_list_test(
        monkeypatch,
        catalog_card=catalog_card,
        current_registry_card_value=catalog_card,
        local_record=local_record,
    )
    api = _api_with_store(_RegistryStoreClient([]))

    response = await api.get_models(status=None)

    assert len(response.data) == 1
    assert response.data[0].registry_card_id == catalog_card.registry_card_id
    assert response.data[0].catalog_source == "registry"
    assert response.data[0].installed is False


async def test_active_qualification_card_uses_matching_local_record(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """The service-owned card remains installed while its lifecycle is active."""

    local_record = _qualification_installed_record(tmp_path)
    qualification_card = local_record.model_card
    _configure_model_list_test(
        monkeypatch,
        catalog_card=qualification_card,
        current_registry_card_value=None,
        local_record=local_record,
    )
    api = _api_with_store(_RegistryStoreClient([]))

    response = await api.get_models(status=None)

    assert len(response.data) == 1
    assert response.data[0].catalog_source == "custom"
    assert response.data[0].installed is True
    assert response.data[0].active_installed_identity == (
        local_record.installed_identity
    )


async def test_builtin_steward_descriptor_has_legacy_compatible_bundled_source(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A built-in virtual service must not masquerade as an installed card."""

    catalog_card = _card("a")
    _configure_model_list_test(
        monkeypatch,
        catalog_card=catalog_card,
        current_registry_card_value=catalog_card,
        local_record=None,
    )
    def _enabled(_api: API) -> bool:
        """Expose the bundled virtual descriptor for this generated catalog."""

        return True

    monkeypatch.setattr(API, "_intelligent_fabric_enabled", _enabled)
    api = _api_with_store(_RegistryStoreClient([]))

    response = await api.get_models(status=None)

    assert len(response.data) == 2
    assert response.data[0].catalog_source == "registry"
    steward = response.data[1]
    assert steward.system_role == "steward"
    assert steward.catalog_source == "bundled"
    assert steward.installed is False
    assert steward.active_installed_identity is None
    assert steward.installed_verification is None
    assert steward.registry_card_id is None


async def test_capability_chat_catalog_entries_have_legacy_compatible_bundled_source(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Delegated capability chat models must not inherit the 'installed' default."""

    catalog_card = _card("a")
    _configure_model_list_test(
        monkeypatch,
        catalog_card=catalog_card,
        current_registry_card_value=catalog_card,
        local_record=None,
    )

    async def _catalogs(_api: API) -> list[ChatCatalog]:
        return [
            ChatCatalog(
                contract="chat.completions@0.2.0",
                target_node="node-1",
                callable_id="openai.chat@0.2.0",
                callable_version="0.2.0",
                descriptor_revision="0123456789abcdef",
                catalog_revision="a" * 64,
                expires_at=9999999999.0,
                models=(ChatModel(id="gpt-5", name="GPT-5", features=()),),
                processing_domain="external",
                usage="unknown",
                usage_label="Provider account",
                maximum_body_bytes=65_536,
            )
        ]

    monkeypatch.setattr(API, "_capability_chat_catalogs", _catalogs)
    api = _api_with_store(_RegistryStoreClient([]))

    response = await api.get_models(status=None)

    assert len(response.data) == 2
    capability = response.data[1]
    assert capability.owned_by == "capability"
    assert capability.catalog_source == "bundled"
    assert capability.installed is False


async def test_model_list_store_timeout_reuses_last_known_snapshot(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """An unreachable store cannot stall or erase the last installed projection."""

    card = _card("a")
    record = _installed_record(tmp_path, card)
    store_client = _RegistryStoreClient(
        [
            {
                "model_id": str(card.model_id),
                "installed_card": record.model_dump(mode="json"),
            }
        ]
    )
    _configure_model_list_test(
        monkeypatch,
        catalog_card=card,
        current_registry_card_value=card,
        local_record=None,
    )
    api = _api_with_store(store_client)
    first = await api.get_models(status=None)
    store_client.block = True
    api._model_list_store_records_cached_at = 0.0
    monkeypatch.setattr(api_main, "_MODEL_LIST_STORE_FETCH_TIMEOUT_SECONDS", 0.01)

    second = await asyncio.wait_for(api.get_models(status=None), timeout=0.1)
    third = await asyncio.wait_for(api.get_models(status=None), timeout=0.1)

    assert store_client.fetch_count == 2
    assert second.data[0].active_installed_identity == (
        first.data[0].active_installed_identity
    )
    assert third.data[0].active_installed_identity == (
        first.data[0].active_installed_identity
    )


async def test_model_store_replacement_invalidates_installed_snapshot(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Store convergence cannot retain another store's installed records."""

    card = _card("a")
    record = _installed_record(tmp_path, card)
    first_store = _RegistryStoreClient(
        [
            {
                "model_id": str(card.model_id),
                "installed_card": record.model_dump(mode="json"),
            }
        ]
    )
    replacement_store = _RegistryStoreClient([])
    _configure_model_list_test(
        monkeypatch,
        catalog_card=card,
        current_registry_card_value=card,
        local_record=None,
    )

    def refresh_capabilities(_api: API) -> None:
        """Keep the runtime convergence test independent of provider state."""

    monkeypatch.setattr(
        API,
        "refresh_config_dependent_capabilities",
        refresh_capabilities,
    )
    api = _api_with_store(first_store)

    first = await api.get_models(status=None)
    api.set_model_store_runtime(
        None,
        cast(ModelStoreClient, cast(object, replacement_store)),
    )
    second = await api.get_models(status=None)

    assert first.data[0].installed is True
    assert second.data[0].installed is False
    assert first_store.fetch_count == 1
    assert replacement_store.fetch_count == 1


def test_store_projection_rejects_mismatched_alias(
    tmp_path: Path,
) -> None:
    """An index key cannot assert installation for a different signed card alias."""

    card = _card("a")
    record = _installed_record(tmp_path, card)

    records = API._store_installed_records(
        [
            {
                "model_id": "example/other@q4",
                "installed_card": record.model_dump(mode="json"),
            }
        ]
    )

    assert records == {}


def test_store_projection_skips_companions_without_warning(tmp_path: Path) -> None:
    """Companion entries are ordinary store content, read on every node's pass."""
    from loguru import logger

    card = _card("a")
    companion = _installed_record(tmp_path, card).model_copy(
        update={
            "artifact_role": "vision_weights",
            "owner_model_id": str(card.model_id),
            "owner_card_id": card.registry_card_id,
        }
    )
    messages: list[str] = []
    handler = logger.add(lambda message: messages.append(str(message)), level="WARNING")
    try:
        records = API._store_installed_records(
            [
                {
                    "model_id": str(card.model_id),
                    "installed_card": companion.model_dump(mode="json"),
                }
            ]
        )
    finally:
        logger.remove(handler)

    assert records == {}
    assert not any("Ignoring" in message for message in messages)


async def test_requirements_bind_store_card_and_context_estimate(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Sizing must use installed A even when the same alias now catalogs B."""
    installed = _card("a").model_copy(
        update={"num_key_value_heads": 8, "context_length": 16384}
    )
    current = _card("b").model_copy(update={"storage_size": Memory.from_gb(100)})
    record = _installed_record(tmp_path, installed)
    _configure_model_list_test(
        monkeypatch,
        catalog_card=current,
        current_registry_card_value=current,
        local_record=None,
    )
    api = _api_with_store(
        _RegistryStoreClient(
            [
                {
                    "model_id": str(installed.model_id),
                    "installed_card": record.model_dump(mode="json"),
                }
            ]
        )
    )
    first = await api.get_model_requirements(str(installed.model_id), 1024)
    larger = await api.get_model_requirements(str(installed.model_id), 8192)
    listing = await api.get_models(status=None)
    assert (
        first.registry_card_id
        == listing.data[0].registry_card_id
        == installed.registry_card_id
    )
    assert first.card_digest == authorized_model_card_digest(installed)
    assert first.storage_bytes == installed.storage_size.in_bytes
    assert (
        first.estimated_memory_bytes
        == estimate_shard_footprint(installed, 1.0, 1024).in_bytes
    )
    assert (
        larger.estimated_memory_bytes
        == estimate_shard_footprint(installed, 1.0, 8192).in_bytes
    )
    assert first.estimated_memory_bytes is not None
    assert larger.estimated_memory_bytes is not None
    assert first.estimated_memory_bytes < larger.estimated_memory_bytes
    assert first.card_digest == larger.card_digest
    assert first.estimate_only is True
    assert first.discrete_gpu_memory_fraction == 0.9


async def test_requirements_preserve_custom_override(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Sizing follows the local custom override, not the store's signed alias."""
    store_record = _installed_record(tmp_path, _card("a"))
    local_record = _custom_installed_record(tmp_path)
    _configure_model_list_test(
        monkeypatch,
        catalog_card=local_record.model_card,
        current_registry_card_value=_card("a"),
        local_record=local_record,
    )
    api = _api_with_store(
        _RegistryStoreClient(
            [
                {
                    "model_id": str(store_record.model_card.model_id),
                    "installed_card": store_record.model_dump(mode="json"),
                }
            ]
        )
    )
    result = await api.get_model_requirements(str(local_record.model_card.model_id))
    assert result.card_digest == authorized_model_card_digest(local_record.model_card)
    assert result.registry_card_id is None
    assert result.estimated_memory_bytes is None


async def test_requirements_store_only_and_hidden_qualification(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A complete store-only card is addressable; retained qualification is not."""
    record = _installed_record(tmp_path, _card("a"))
    _configure_model_list_test(
        monkeypatch,
        catalog_card=None,
        current_registry_card_value=None,
        local_record=None,
    )
    api = _api_with_store(
        _RegistryStoreClient(
            [
                {
                    "model_id": str(record.model_card.model_id),
                    "installed_card": record.model_dump(mode="json"),
                }
            ]
        )
    )
    result = await api.get_model_requirements(str(record.model_card.model_id))
    assert result.card_digest == authorized_model_card_digest(record.model_card)
    qualification = _qualification_installed_record(tmp_path)
    hidden_api = _api_with_store(
        _RegistryStoreClient(
            [
                {
                    "model_id": str(qualification.model_card.model_id),
                    "installed_card": qualification.model_dump(mode="json"),
                }
            ]
        )
    )
    with pytest.raises(HTTPException) as exc:
        await hidden_api.get_model_requirements(str(qualification.model_card.model_id))
    assert exc.value.status_code == 404


async def test_requirements_http_bounds_and_unknown_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The HTTP edge rejects invalid context and never discovers unknown aliases."""
    card = _card("a").model_copy(update={"context_length": 4096})
    _configure_model_list_test(
        monkeypatch,
        catalog_card=card,
        current_registry_card_value=card,
        local_record=None,
    )
    api = _api_with_store(_RegistryStoreClient([]))
    app = FastAPI()
    app.get("/models/requirements")(api.get_model_requirements)
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        for context in (0, -1, 4097, 1_048_577):
            response = await client.get(
                "/models/requirements",
                params={"model_id": str(card.model_id), "context_tokens": context},
            )
            assert response.status_code == 422
        unknown = await client.get(
            "/models/requirements", params={"model_id": "unknown/repo"}
        )
        assert unknown.status_code == 404
        valid = await client.get(
            "/models/requirements",
            params={"model_id": str(card.model_id), "context_tokens": 4096},
        )
        assert valid.status_code == 200
        assert valid.json()["estimated_memory_bytes"] is None
        assert valid.json()["context_tokens"] == 4096


def test_authorized_card_digest_covers_content_not_snapshot() -> None:
    """Copied registry IDs cannot disguise altered cards; publication can repeat."""
    card = _card("a")
    digest = authorized_model_card_digest(card)
    assert digest == authorized_model_card_digest(
        card.model_copy(update={"registry_snapshot_id": "snapshot_later"})
    )
    for update in (
        {"storage_size": Memory.from_gb(100)},
        {"source_revision": "b" * 40},
        {"num_key_value_heads": 8},
        {"context_length": 100},
    ):
        assert digest != authorized_model_card_digest(card.model_copy(update=update))
    assert digest == authorized_model_card_digest(
        ModelCard.model_validate_json(card.model_dump_json())
    )


@pytest.mark.parametrize("text_generation", [True, False])
async def test_requirements_projector_and_non_text_memory(
    monkeypatch: pytest.MonkeyPatch, text_generation: bool
) -> None:
    """Projector disk is included; text geometry cannot size a speech runner."""
    card = _card("a").model_copy(
        update={
            "gguf_file": "model.gguf",
            "num_key_value_heads": 8,
            "vision": VisionCardConfig(
                projector_file="mmproj.gguf", projector_size=1048576
            ),
            "tasks": [
                ModelTask.TextGeneration if text_generation else ModelTask.SpeechToText
            ],
        }
    )
    _configure_model_list_test(
        monkeypatch,
        catalog_card=card,
        current_registry_card_value=card,
        local_record=None,
    )
    result = await _api_with_store(_RegistryStoreClient([])).get_model_requirements(
        str(card.model_id)
    )
    assert result.storage_bytes == card.storage_size.in_bytes + 1048576
    if text_generation:
        assert (
            result.estimated_memory_bytes
            == estimate_shard_footprint(card, 1.0).in_bytes
        )
    else:
        assert result.estimated_memory_bytes is None


async def test_requirements_only_artifact_incompleteness_blocks_admission(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Model-level evidence cannot manufacture an artifact admission blocker."""
    claims = (
        RegistryCapabilityClaim(
            capability_id="model-note",
            scope="model",
            status="incomplete",
            source="agent_analysis",
            confidence=1.0,
        ),
        RegistryCapabilityClaim(
            capability_id="vision",
            scope="artifact",
            status="incomplete",
            source="artifact_manifest",
            confidence=1.0,
        ),
        RegistryCapabilityClaim(
            capability_id="text",
            scope="artifact",
            status="complete",
            source="artifact_manifest",
            confidence=1.0,
        ),
    )
    card = _card("a").model_copy(update={"registry_capability_claims": claims})
    _configure_model_list_test(
        monkeypatch,
        catalog_card=card,
        current_registry_card_value=card,
        local_record=None,
    )
    result = await _api_with_store(_RegistryStoreClient([])).get_model_requirements(
        str(card.model_id)
    )
    assert result.incomplete_capabilities == ("vision",)
    assert result.required_capabilities == ("text",)
