# pyright: reportPrivateUsage=false
"""Store-client download requests preserve a selected GGUF file."""

from pathlib import Path
from types import TracebackType
from typing import Callable, Self

import pytest
from aiohttp import web

import skulk.shared.models.remote_code_approval as approval_module
import skulk.store.model_store_server as model_store_server_module
from skulk.shared.models.model_cards import (
    ArtifactBundleConfig,
    ArtifactBundleFile,
    ModelCard,
    ModelTask,
)
from skulk.shared.types.common import ModelId
from skulk.shared.types.memory import Memory
from skulk.store import model_store_client
from skulk.store.config import SkulkConfig
from skulk.store.installed_cards import build_installed_card_record
from skulk.store.model_store_client import ModelStoreClient
from skulk.store.model_store_server import ModelStoreServer


def _no_cluster_approvals(_config: SkulkConfig | None = None) -> frozenset[str]:
    """Return an explicitly empty injected cluster trust set."""
    return frozenset()


def _cluster_approvals_for(
    card_id: str,
) -> Callable[[SkulkConfig | None], frozenset[str]]:
    """Build a typed injected cluster-trust reader for one card identity."""

    def approvals(_config: SkulkConfig | None = None) -> frozenset[str]:
        return frozenset({card_id})

    return approvals


class _Response:
    status = 200

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(
        self,
        _exc_type: type[BaseException] | None,
        _exc: BaseException | None,
        _traceback: TracebackType | None,
    ) -> None:
        return None

    async def json(self) -> object:
        return {"status": "pending"}


class _Session:
    def __init__(self) -> None:
        self.requests: list[tuple[str, object | None]] = []

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(
        self,
        _exc_type: type[BaseException] | None,
        _exc: BaseException | None,
        _traceback: TracebackType | None,
    ) -> None:
        return None

    def post(self, url: str, *, json: object | None = None) -> _Response:
        self.requests.append((url, json))
        return _Response()

    def delete(self, url: str) -> _Response:
        self.requests.append((url, None))
        return _Response()


def _registry_card() -> ModelCard:
    """Build one signed card whose artifact can execute repository code."""
    return ModelCard(
        model_id=ModelId("org/model"),
        source_revision="b" * 40,
        storage_size=Memory.from_bytes(1024),
        n_layers=4,
        hidden_size=64,
        supports_tensor=False,
        tasks=[ModelTask.TextGeneration],
        trust_remote_code=True,
        registry_card_id=f"card_{'a' * 52}",
        registry_snapshot_id="snapshot_1_test",
        registry_provenance="agent",
    )


def _bundle_card() -> ModelCard:
    """Build one signed card with an exact v2 artifact bundle."""
    return _registry_card().model_copy(
        update={
            "artifact_bundle": ArtifactBundleConfig(
                bundle_id=f"bundle_{'a' * 52}",
                files=(ArtifactBundleFile(path="model.gguf", size_bytes=1024),),
                download_size=1024,
            )
        }
    )


@pytest.mark.anyio
async def test_store_host_rejects_a_changed_artifact_bundle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A bundle pin prevents an alias race from selecting different bytes."""
    card = _bundle_card()

    async def cards() -> list[ModelCard]:
        return [card]

    monkeypatch.setattr(model_store_server_module, "get_all_model_cards", cards)

    with pytest.raises(web.HTTPConflict, match="immutable registry artifact"):
        await ModelStoreServer._require_remote_code_download_approval(
            str(card.model_id),
            None,
            artifact_bundle_id=f"bundle_{'b' * 52}",
            source_repository=str(card.artifact_repository),
            source_revision=card.source_revision,
            pinned_gguf=card.gguf_file,
        )


@pytest.mark.anyio
async def test_store_host_accepts_repository_code_authorized_by_publication(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The canonical store treats signed publication as authorization."""
    card = _registry_card()

    async def cards() -> list[ModelCard]:
        return [card]

    monkeypatch.setattr(model_store_server_module, "get_all_model_cards", cards)
    monkeypatch.setattr(
        approval_module,
        "approved_remote_code_identities",
        _no_cluster_approvals,
    )

    retained = await ModelStoreServer._require_remote_code_download_approval(
        str(card.model_id),
        card.registry_card_id,
        source_repository=None,
        source_revision=card.source_revision,
        pinned_gguf=None,
    )

    assert retained == card


@pytest.mark.anyio
async def test_store_host_omitted_card_id_selects_current_signed_card(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Legacy callers may omit the immutable ID and still select current."""

    card = _registry_card()
    installed_old_card = card.model_copy(
        update={
            "source_revision": "c" * 40,
            "registry_card_id": f"card_{'b' * 52}",
        }
    )

    async def cards() -> list[ModelCard]:
        return [installed_old_card]

    def current_card(_model_id: ModelId) -> ModelCard:
        return card

    monkeypatch.setattr(model_store_server_module, "get_all_model_cards", cards)
    monkeypatch.setattr(
        model_store_server_module,
        "get_current_registry_card",
        current_card,
    )
    monkeypatch.setattr(
        approval_module,
        "approved_remote_code_identities",
        _cluster_approvals_for(card.registry_card_id or ""),
    )

    retained = await ModelStoreServer._require_remote_code_download_approval(
        str(card.model_id),
        None,
        source_repository=str(card.artifact_repository),
        source_revision=card.source_revision,
        pinned_gguf=card.gguf_file,
    )

    assert retained == card


@pytest.mark.anyio
async def test_store_host_allows_uncatalogued_download_without_card_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Hugging Face search may acquire an artifact absent from the catalog."""

    async def no_cards() -> list[ModelCard]:
        return []

    def no_current_card(_model_id: ModelId) -> None:
        return None

    monkeypatch.setattr(model_store_server_module, "get_all_model_cards", no_cards)
    monkeypatch.setattr(
        model_store_server_module,
        "get_current_registry_card",
        no_current_card,
    )

    retained = await ModelStoreServer._require_remote_code_download_approval(
        "org/unassociated",
        None,
        source_repository="org/unassociated",
        source_revision=None,
        pinned_gguf=None,
    )

    assert retained is None


@pytest.mark.anyio
async def test_store_host_rejects_unknown_explicit_card_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An asserted immutable card identity must always be verifiable."""

    async def no_cards() -> list[ModelCard]:
        return []

    async def no_card_by_id(
        _card_id: str,
        *,
        refresh_on_miss: bool = False,
    ) -> None:
        assert refresh_on_miss
        return None

    monkeypatch.setattr(model_store_server_module, "get_all_model_cards", no_cards)
    monkeypatch.setattr(
        model_store_server_module,
        "get_registry_card_by_id",
        no_card_by_id,
    )

    with pytest.raises(web.HTTPConflict, match="cannot verify"):
        await ModelStoreServer._require_remote_code_download_approval(
            "org/unassociated",
            f"card_{'f' * 52}",
            source_repository="org/unassociated",
            source_revision=None,
            pinned_gguf=None,
        )


def test_peer_import_loopback_guard_rejects_forwarding_headers() -> None:
    model_store_server_module._require_loopback_peer_import("127.0.0.1", {})

    with pytest.raises(web.HTTPForbidden, match="proxy forwarding"):
        model_store_server_module._require_loopback_peer_import(
            "127.0.0.1",
            {"X-Forwarded-For": "203.0.113.10"},
        )
    with pytest.raises(web.HTTPForbidden, match="proxy forwarding"):
        model_store_server_module._require_loopback_peer_import(
            "127.0.0.1",
            {"x-forwarded-proto": "https"},
        )
    with pytest.raises(web.HTTPForbidden, match="browser cross-origin"):
        model_store_server_module._require_loopback_peer_import(
            "127.0.0.1",
            {"Origin": "https://evil.example"},
        )
    with pytest.raises(web.HTTPForbidden, match="browser cross-origin"):
        model_store_server_module._require_loopback_peer_import(
            "127.0.0.1",
            {"Sec-Fetch-Site": "cross-site"},
        )
    with pytest.raises(web.HTTPForbidden, match="loopback-only"):
        model_store_server_module._require_loopback_peer_import(
            "203.0.113.10",
            {},
        )


@pytest.mark.anyio
async def test_store_server_mutating_routes_reject_browser_csrf_and_non_json_imports(
    tmp_path: Path,
) -> None:
    """Mutating store endpoints reject browser headers and non-JSON /imports."""
    from aiohttp.test_utils import make_mocked_request

    from skulk.store.model_store import ModelStore

    store = ModelStore(tmp_path / "store")
    server = ModelStoreServer(store, host="127.0.0.1", port=0)

    non_json_import = make_mocked_request(
        "POST",
        "/imports",
        headers={"Content-Type": "text/plain"},
    ).clone(remote="127.0.0.1")
    with pytest.raises(web.HTTPUnsupportedMediaType, match="application/json"):
        await server._handle_peer_import(non_json_import)

    for handler, method, path in (
        (server._handle_delete_model, "DELETE", "/models/org%2Fmodel"),
        (server._handle_download_request, "POST", "/models/org%2Fmodel/download"),
        (
            server._handle_download_cancellation,
            "DELETE",
            "/models/org%2Fmodel/download",
        ),
    ):
        req = make_mocked_request(
            method,
            path,
            headers={"Origin": "https://evil.example"},
            match_info={"model_id": "org/model"},
        )
        with pytest.raises(web.HTTPForbidden, match="browser cross-origin"):
            await handler(req)


@pytest.mark.anyio
async def test_peer_import_rejects_public_source_url_and_verified_downgrade(
    tmp_path: Path,
) -> None:
    """Peer import refuses public hosts and cannot downgrade verified canonical entries."""
    from skulk.store.model_store import ModelStore

    store_root = tmp_path / "store"
    store = ModelStore(store_root)
    trusted_card = _registry_card()
    artifact = store_root / "org--model"
    artifact.mkdir(parents=True)
    (artifact / "model.safetensors").write_bytes(b"weights")
    (artifact / ".skulk-source-revision").write_text(
        f"{trusted_card.source_revision}\n"
    )
    verified_record = build_installed_card_record(artifact, trusted_card)

    for untrusted_url in (
        "https://attacker.example",
        "http://134744072:52415",
    ):
        with pytest.raises(ValueError, match="loopback or trusted-fabric peer"):
            await store.import_peer_artifact(
                verified_record,
                source_base_url=untrusted_url,
                capability_token="tok",
                target_node_id="store-node",
            )

    store.register_model(
        str(trusted_card.model_id),
        artifact,
        ["model.safetensors"],
        7,
        installed_card=verified_record,
    )
    custom_record = verified_record.model_copy(update={"verification": "custom"})
    with pytest.raises(ValueError, match="cannot overwrite a registry-verified"):
        await store.import_peer_artifact(
            custom_record,
            source_base_url="http://127.0.0.1:52415",
            capability_token="tok",
            target_node_id="store-node",
        )


@pytest.mark.anyio
async def test_peer_import_disables_redirects_and_env_proxies(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Peer import refuses HTTP redirects instead of following them to external hosts."""
    from aiohttp import web

    import skulk.store.model_store as model_store_module
    from skulk.store.model_store import ModelStore

    monkeypatch.setattr(model_store_module, "MINIMUM_STAGING_FREE_DISK_BYTES", 0)
    store_root = tmp_path / "store"
    store = ModelStore(store_root)
    trusted_card = _registry_card()
    source_artifact = tmp_path / "source"
    source_artifact.mkdir(parents=True)
    (source_artifact / "model.safetensors").write_bytes(b"weights")
    (source_artifact / ".skulk-source-revision").write_text(
        f"{trusted_card.source_revision}\n"
    )
    record = build_installed_card_record(source_artifact, trusted_card)

    async def redirect_handler(_request: web.Request) -> web.StreamResponse:
        raise web.HTTPFound(location="https://attacker.example/weights")

    app = web.Application()
    app.router.add_get(
        "/store/internal/exports/{capability_token}/{path:.*}",
        redirect_handler,
    )
    from aiohttp.test_utils import TestServer

    server = TestServer(app, host="127.0.0.1")
    await server.start_server()
    try:
        base_url = str(server.make_url("")).rstrip("/")
        with pytest.raises(RuntimeError, match="HTTP 302"):
            await store.import_peer_artifact(
                record,
                source_base_url=base_url,
                capability_token="tok",
                target_node_id="store-node",
            )
    finally:
        await server.close()


@pytest.mark.anyio
async def test_peer_import_uses_idna2008_for_dns_and_pinned_resolver(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Peer import canonicalizes sharp-s IDN hosts identically for DNS and aiohttp."""
    import socket

    from aiohttp import web
    from aiohttp.test_utils import TestServer

    import skulk.store.model_store as model_store_module
    from skulk.store.model_store import ModelStore

    monkeypatch.setattr(model_store_module, "MINIMUM_STAGING_FREE_DISK_BYTES", 0)
    store = ModelStore(tmp_path / "store")
    trusted_card = _registry_card()
    source_artifact = tmp_path / "source"
    source_artifact.mkdir(parents=True)
    (source_artifact / "model.safetensors").write_bytes(b"weights")
    (source_artifact / ".skulk-source-revision").write_text(
        f"{trusted_card.source_revision}\n"
    )
    record = build_installed_card_record(source_artifact, trusted_card)

    async def export_handler(_request: web.Request) -> web.StreamResponse:
        return web.Response(body=b"weights")

    app = web.Application()
    app.router.add_get(
        "/store/internal/exports/{capability_token}/{path:.*}",
        export_handler,
    )
    server = TestServer(app, host="127.0.0.1")
    await server.start_server()
    try:
        port = server.make_url("").port
        assert port is not None
        seen_hosts: list[str] = []

        def _fake_getaddrinfo(
            host: str,
            req_port: int,
            family: int = 0,
            socktype: int = 0,
        ) -> list[tuple[int, int, int, str, tuple[str, int]]]:
            _ = (family, socktype)
            seen_hosts.append(host)
            return [(int(socket.AF_INET), int(socket.SOCK_STREAM), 6, "", ("127.0.0.1", req_port))]

        monkeypatch.setattr(socket, "getaddrinfo", _fake_getaddrinfo)
        entry = await store.import_peer_artifact(
            record,
            source_base_url=f"http://faß.local:{port}",
            capability_token="tok",
            target_node_id="store-node",
        )
        assert seen_hosts == ["xn--fa-hia.local"]
        assert entry.model_id == str(trusted_card.model_id)
    finally:
        await server.close()


@pytest.mark.anyio
async def test_peer_import_revalidates_registry_card_metadata(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A peer cannot alter card behavior while retaining a signed card ID."""

    trusted_card = _registry_card()
    artifact = tmp_path / "artifact"
    artifact.mkdir()
    (artifact / "model.safetensors").write_bytes(b"weights")
    (artifact / ".skulk-source-revision").write_text(
        f"{trusted_card.source_revision}\n"
    )
    trusted_record = build_installed_card_record(artifact, trusted_card)
    tampered_record = trusted_record.model_copy(
        update={
            "model_card": trusted_card.model_copy(update={"hidden_size": 128})
        }
    )

    async def card_by_id(
        _card_id: str,
        *,
        refresh_on_miss: bool = False,
    ) -> ModelCard:
        assert refresh_on_miss
        return trusted_card

    monkeypatch.setattr(model_store_server_module, "get_registry_card_by_id", card_by_id)
    monkeypatch.setattr(
        model_store_server_module,
        "get_current_registry_cards",
        lambda: (trusted_card,),
    )

    await model_store_server_module._require_trusted_registry_peer_record(
        trusted_record
    )
    with pytest.raises(web.HTTPConflict, match="TUF-verified registry card"):
        await model_store_server_module._require_trusted_registry_peer_record(
            tampered_record
        )


@pytest.mark.anyio
async def test_peer_import_revalidates_registry_companion_ownership(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verified companion imports must match the owning signed declaration."""

    trusted_payload = _registry_card().model_dump(mode="json")
    trusted_payload["runtime"] = {
        "mtp_sidecar_repo": "org/model-mtp",
        "mtp_sidecar_revision": "c" * 40,
    }
    trusted_card = ModelCard.model_validate(trusted_payload)
    artifact = tmp_path / "companion"
    artifact.mkdir()
    (artifact / "mtp.safetensors").write_bytes(b"weights")
    (artifact / ".skulk-source-revision").write_text(f"{'c' * 40}\n")
    record = build_installed_card_record(
        artifact,
        trusted_card,
        artifact_role="mtp_sidecar",
        artifact_model_id="org/model-mtp",
        owner_model_id=str(trusted_card.model_id),
        owner_card_id=trusted_card.registry_card_id,
        artifact_repository="org/model-mtp",
        artifact_revision="c" * 40,
        artifact_file=None,
    )

    async def card_by_id(
        _card_id: str,
        *,
        refresh_on_miss: bool = False,
    ) -> ModelCard:
        assert refresh_on_miss
        return trusted_card

    monkeypatch.setattr(model_store_server_module, "get_registry_card_by_id", card_by_id)
    monkeypatch.setattr(
        model_store_server_module,
        "get_current_registry_cards",
        lambda: (trusted_card,),
    )

    await model_store_server_module._require_trusted_registry_peer_record(record)
    with pytest.raises(web.HTTPConflict, match="artifact identity"):
        await model_store_server_module._require_trusted_registry_peer_record(
            record.model_copy(update={"owner_model_id": "org/different"})
        )


@pytest.mark.anyio
async def test_store_host_rejects_unverifiable_registry_identity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A caller cannot bind another alias to an approved immutable card id."""

    async def cards() -> list[ModelCard]:
        return [_registry_card()]

    monkeypatch.setattr(model_store_server_module, "get_all_model_cards", cards)

    with pytest.raises(web.HTTPConflict, match="immutable registry artifact"):
        await ModelStoreServer._require_remote_code_download_approval(
            "org/different",
            f"card_{'a' * 52}",
            source_repository=None,
            source_revision="b" * 40,
            pinned_gguf=None,
        )


@pytest.mark.anyio
async def test_store_host_refreshes_once_for_new_registry_card(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Independent store/API refresh intervals do not reject a rollout."""
    card = _registry_card().model_copy(update={"trust_remote_code": False})
    refreshes: list[str] = []

    async def stale_cards() -> list[ModelCard]:
        return []

    async def refreshed_card(
        card_id: str,
        *,
        refresh_on_miss: bool = False,
    ) -> ModelCard | None:
        assert refresh_on_miss
        refreshes.append(card_id)
        return card

    monkeypatch.setattr(model_store_server_module, "get_all_model_cards", stale_cards)
    monkeypatch.setattr(
        model_store_server_module,
        "get_registry_card_by_id",
        refreshed_card,
    )

    await ModelStoreServer._require_remote_code_download_approval(
        str(card.model_id),
        card.registry_card_id,
        source_repository=None,
        source_revision=card.source_revision,
        pinned_gguf=None,
    )

    assert refreshes == [card.registry_card_id]


@pytest.mark.anyio
async def test_store_host_binds_approval_to_exact_artifact(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An approved card ID cannot authorize bytes from another revision."""
    card = _registry_card()

    async def cards() -> list[ModelCard]:
        return [card]

    monkeypatch.setattr(model_store_server_module, "get_all_model_cards", cards)

    with pytest.raises(web.HTTPConflict, match="immutable registry artifact"):
        await ModelStoreServer._require_remote_code_download_approval(
            str(card.model_id),
            card.registry_card_id,
            source_repository=None,
            source_revision="c" * 40,
            pinned_gguf=None,
        )


@pytest.mark.anyio
async def test_store_host_binds_companion_to_full_owning_card(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A companion repository retains and is authorized by its owning card."""
    payload = _registry_card().model_dump(mode="json")
    payload["trust_remote_code"] = False
    payload["runtime"] = {
        "mtp_sidecar_repo": "org/model-mtp",
        "mtp_sidecar_revision": "c" * 40,
        "mtp_heads": True,
    }
    owner = ModelCard.model_validate(payload)

    async def cards() -> list[ModelCard]:
        return [owner]

    monkeypatch.setattr(model_store_server_module, "get_all_model_cards", cards)

    retained = await ModelStoreServer._require_remote_code_download_approval(
        "org/model-mtp",
        None,
        source_repository="org/model-mtp",
        source_revision="c" * 40,
        pinned_gguf=None,
        owner_model_id=str(owner.model_id),
        owner_registry_card_id=owner.registry_card_id,
        artifact_role="mtp_sidecar",
    )

    assert retained == owner


@pytest.mark.anyio
async def test_store_host_binds_a_video_companion_to_its_pinned_revision(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A preprocessor repository downloads only at the revision its owner pins."""
    payload = _registry_card().model_dump(mode="json")
    payload["trust_remote_code"] = False
    payload["tasks"] = ["TextToVideo"]
    payload["video"] = {
        "modes": ["t2va"],
        "companions": [
            {
                "kind": "preprocessor",
                "name": "pose",
                "role": "pose_estimator",
                "path": "checkpoints/pose.safetensors",
                "repo": "org/pose",
                "revision": "d" * 40,
            }
        ],
    }
    owner = ModelCard.model_validate(payload)

    async def cards() -> list[ModelCard]:
        return [owner]

    monkeypatch.setattr(model_store_server_module, "get_all_model_cards", cards)

    async def request(revision: str) -> ModelCard | None:
        return await ModelStoreServer._require_remote_code_download_approval(
            "org/pose",
            None,
            source_repository="org/pose",
            source_revision=revision,
            pinned_gguf=None,
            owner_model_id=str(owner.model_id),
            owner_registry_card_id=owner.registry_card_id,
            artifact_role="video_companion",
        )

    assert await request("d" * 40) == owner
    with pytest.raises(web.HTTPConflict, match="disagrees with immutable owning card"):
        await request("e" * 40)


@pytest.mark.anyio
async def test_store_host_rejects_refreshed_companion_owner_alias_mismatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A valid card ID cannot certify a caller-supplied different owner alias."""

    payload = _registry_card().model_dump(mode="json")
    payload["trust_remote_code"] = False
    payload["runtime"] = {
        "mtp_sidecar_repo": "org/model-mtp",
        "mtp_sidecar_revision": "c" * 40,
        "mtp_heads": True,
    }
    owner = ModelCard.model_validate(payload)

    async def stale_cards() -> list[ModelCard]:
        return []

    async def refreshed_card(
        _card_id: str,
        *,
        refresh_on_miss: bool = False,
    ) -> ModelCard:
        assert refresh_on_miss
        return owner

    monkeypatch.setattr(model_store_server_module, "get_all_model_cards", stale_cards)
    monkeypatch.setattr(
        model_store_server_module,
        "get_registry_card_by_id",
        refreshed_card,
    )

    with pytest.raises(web.HTTPConflict, match="cannot verify"):
        await ModelStoreServer._require_remote_code_download_approval(
            "org/model-mtp",
            None,
            source_repository="org/model-mtp",
            source_revision="c" * 40,
            pinned_gguf=None,
            owner_model_id="org/different-owner",
            owner_registry_card_id=owner.registry_card_id,
            artifact_role="mtp_sidecar",
        )


@pytest.mark.anyio
async def test_store_host_accepts_bundled_companion_owner_without_registry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Bundled fallback cards authorize their declared companion offline."""
    payload = _registry_card().model_dump(mode="json")
    payload.update(
        {
            "registry_card_id": None,
            "registry_snapshot_id": None,
            "trust_remote_code": False,
            "runtime": {
                "mtp_sidecar_repo": "org/model-mtp",
                "mtp_sidecar_revision": "c" * 40,
                "mtp_heads": True,
            },
        }
    )
    owner = ModelCard.model_validate(payload)

    async def cards() -> list[ModelCard]:
        return [owner]

    monkeypatch.setattr(model_store_server_module, "get_all_model_cards", cards)

    retained = await ModelStoreServer._require_remote_code_download_approval(
        "org/model-mtp",
        None,
        source_repository="org/model-mtp",
        source_revision="c" * 40,
        pinned_gguf=None,
        owner_model_id=str(owner.model_id),
        owner_registry_card_id=None,
        artifact_role="mtp_sidecar",
    )

    assert retained == owner


@pytest.mark.anyio
async def test_store_client_sends_requested_gguf_pin(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session = _Session()

    def fake_session_factory(**_kwargs: object) -> _Session:
        return session

    monkeypatch.setattr(
        model_store_client,
        "create_http_session",
        fake_session_factory,
    )
    client = ModelStoreClient(store_host="store.local", store_port=58080)

    result = await client.request_store_download(
        "org/model",
        gguf_file="model-IQ3_XXS.gguf",
        source_revision="0123456789abcdef0123456789abcdef01234567",
    )

    assert result == {"status": "pending"}
    assert session.requests == [
        (
            "http://store.local:58080/models/org%2Fmodel/download",
            {
                "gguf_file": "model-IQ3_XXS.gguf",
                "source_revision": "0123456789abcdef0123456789abcdef01234567",
            },
        )
    ]


@pytest.mark.anyio
async def test_store_client_sends_signed_artifact_identity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Manual store requests preserve the card identity bound to approval."""
    session = _Session()

    def fake_session_factory(**_kwargs: object) -> _Session:
        return session

    monkeypatch.setattr(model_store_client, "create_http_session", fake_session_factory)
    client = ModelStoreClient(store_host="store.local", store_port=58080)

    await client.request_store_download(
        "org/model@q4",
        gguf_file="model-Q4.gguf",
        source_revision="a" * 40,
        source_repository="org/model",
        registry_card_id=f"card_{'b' * 52}",
        artifact_bundle_id=f"bundle_{'c' * 52}",
    )

    assert session.requests == [
        (
            "http://store.local:58080/models/org%2Fmodel%40q4/download",
            {
                "gguf_file": "model-Q4.gguf",
                "source_revision": "a" * 40,
                "source_repository": "org/model",
                "registry_card_id": f"card_{'b' * 52}",
                "artifact_bundle_id": f"bundle_{'c' * 52}",
            },
        )
    ]


@pytest.mark.anyio
async def test_store_client_cancels_the_canonical_download(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session = _Session()

    def fake_session_factory(**_kwargs: object) -> _Session:
        return session

    monkeypatch.setattr(
        model_store_client,
        "create_http_session",
        fake_session_factory,
    )
    client = ModelStoreClient(store_host="store.local", store_port=58080)

    cancelled = await client.cancel_store_download("org/model")

    assert cancelled
    assert session.requests == [
        ("http://store.local:58080/models/org%2Fmodel/download", None)
    ]


class _RejectionResponse(_Response):
    """A store-host refusal whose body carries the operator-readable reason."""

    def __init__(self, status: int, body: str) -> None:
        self.status = status
        self._body = body

    async def text(self) -> str:
        return self._body


class _RejectingSession(_Session):
    def __init__(self, response: _RejectionResponse) -> None:
        super().__init__()
        self._response = response

    def post(self, url: str, *, json: object | None = None) -> _Response:
        self.requests.append((url, json))
        return self._response


@pytest.mark.anyio
async def test_store_client_preserves_the_rejection_reason(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A non-2xx store answer keeps the body's explanation, not just the code.

    The dashboard shows this string to the operator; a bare "HTTP 409" names
    nothing to act on while the store's own reason does.
    """
    session = _RejectingSession(
        _RejectionResponse(
            409, "409: Requested immutable card is not available for this alias"
        )
    )

    def fake_session_factory(**_kwargs: object) -> _RejectingSession:
        return session

    monkeypatch.setattr(
        model_store_client, "create_http_session", fake_session_factory
    )
    client = ModelStoreClient(store_host="store.local", store_port=58080)

    result = await client.request_store_download("org/model")

    assert result["status"] == "error"
    error = result["error"]
    assert isinstance(error, str)
    assert error.startswith("HTTP 409: ")
    assert "immutable card" in error


@pytest.mark.anyio
async def test_worker_download_request_keeps_the_rejection_reason(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A node refused while staging a model says why, not only "HTTP 409".

    This message is what the node logs and what the master records for the
    failed staging. The store's reason tells an operator that the placement
    named a card the store no longer holds.
    """
    session = _RejectingSession(
        _RejectionResponse(
            409,
            "409: the model store already holds the current signed card for "
            "org/model",
        )
    )

    def fake_session_factory(**_kwargs: object) -> _RejectingSession:
        return session

    monkeypatch.setattr(
        model_store_client, "create_http_session", fake_session_factory
    )
    client = ModelStoreClient(store_host="store.local", store_port=58080)

    with pytest.raises(
        RuntimeError,
        match="HTTP 409: 409: the model store already holds the current signed card",
    ):
        await client.request_and_wait_for_download("org/model")


@pytest.mark.anyio
async def test_store_client_reports_a_bodyless_rejection_by_code(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session = _RejectingSession(_RejectionResponse(503, "  "))

    def fake_session_factory(**_kwargs: object) -> _RejectingSession:
        return session

    monkeypatch.setattr(
        model_store_client, "create_http_session", fake_session_factory
    )
    client = ModelStoreClient(store_host="store.local", store_port=58080)

    result = await client.request_store_download("org/model")

    assert result == {"status": "error", "error": "HTTP 503"}
