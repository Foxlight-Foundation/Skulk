# pyright: reportPrivateUsage=false
"""An approved Library copy runs on another node without entering Model Store."""

from __future__ import annotations

import asyncio
import json
import shutil
import threading
import time
from collections.abc import AsyncIterator, Callable, Iterable
from pathlib import Path
from types import SimpleNamespace
from typing import cast
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from aiohttp.test_utils import TestServer
from fastapi import FastAPI, Request
from foxlight_model_preservation.local_host.library import Library
from foxlight_model_preservation.local_host.owner import Copy, Journal
from foxlight_model_preservation.signing import encode_record
from foxlight_model_preservation.storage import object_path

from skulk.api.library_transfer import (
    PeerLibraryTransfer,
    find_peer_library,
    peer_library_source,
)
from skulk.api.main import API
from skulk.api.sovereign import SovereignPlacement
from skulk.api.types import LibraryExportRequest
from skulk.download.shard_downloader import ShardDownloader
from skulk.shared.load_failure import LoadFailure
from skulk.shared.models.model_cards import ModelCard
from skulk.shared.types.common import NodeId
from skulk.shared.types.profiling import NetworkInterfaceInfo, NodeNetworkInfo
from skulk.shared.types.state import State
from skulk.shared.types.worker.shards import PipelineShardMetadata
from skulk.store.config import StagingNodeConfig
from skulk.store.installed_cards import (
    LIBRARY_SOURCE_MARKER,
    InstalledFileManifestEntry,
    build_file_manifest,
    read_installed_card,
)
from skulk.store.library_source import LibraryTransfer
from skulk.store.model_store import ModelStore
from skulk.store.model_store_client import (
    ModelNotInStoreError,
    ModelStoreClient,
    ModelStoreDownloader,
    StoreUnreachableError,
)
from skulk.store.model_store_server import ModelStoreServer
from skulk.store.peer_exports import ArtifactExportManager
from skulk.store.sovereign_desktop import DesktopConnection
from skulk.store.sovereign_library import (
    LibraryModel,
    StoredArtifact,
    browse_library,
    store_registry_lookup,
)
from skulk.store.sovereign_session import Connection, LibrarySession, Progress
from skulk.store.staging_eviction import (
    MINIMUM_STAGING_FREE_DISK_BYTES,
    list_staged_models,
)
from skulk.store.tests.test_preservation import _capture
from skulk.utils.runtime_files import private_directory, write_private

_WORKER = NodeId("worker-node")
_WORKER_IP = "192.168.7.20"
_LIBRARY_URL = "http://library-node:52415"


class _Library:
    """One machine with a connected Library, and no Model Store of its own."""

    def __init__(self, home: Path, model: LibraryModel) -> None:
        self.home = home
        self.model = model
        self.connected = True
        self.api = object.__new__(API)
        self.api.node_id = NodeId("library-node")
        self.api.state = State(
            node_network={
                _WORKER: NodeNetworkInfo(
                    interfaces=[NetworkInterfaceInfo(name="en0", ip_address=_WORKER_IP)]
                )
            }
        )
        self.api._artifact_exports = ArtifactExportManager()
        self.api._sovereign = SovereignPlacement(self.api, home, "b" * 64)
        app = FastAPI()
        app.post("/store/internal/library-exports")(self.api.create_library_export)
        app.get("/store/internal/exports/{capability_token}/{relative_path:path}")(
            self.api.read_artifact_export
        )
        self.app = app

    def transport(self, address: str = _WORKER_IP) -> httpx.ASGITransport:
        return httpx.ASGITransport(app=self.app, client=(address, 50000))


@pytest.fixture
def library(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterable[_Library]:
    yield from _library(tmp_path, monkeypatch, "")


def _library(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    sidecar: str,
    *,
    external: bool = False,
) -> Iterable[_Library]:
    capture = _capture(tmp_path, monkeypatch, owner_bundle=True, sidecar=sidecar)
    home = tmp_path / "library"
    private_directory(home)
    storage = Library(home)
    if external:
        enrollment = storage.review(str(tmp_path / "external"))
        storage.setup(str(enrollment["review_id"]))
    private_directory(storage.root() / "copies")
    receipt = Copy(
        copy_id="1" * 64,
        manifest_id=capture.manifest_id,
        name="Test",
        size_bytes=17,
        member_count=2 if sidecar else 1,
        trust=capture.trust,
    )
    capture.store.rename(storage.root() / "copies" / receipt.copy_id)
    write_private(home / "journal.json", encode_record(Journal(copies=(receipt,))))
    write_private(home / "capture-trust.json", encode_record(capture.trust))
    (model,), errors = browse_library(home, lambda _: True)
    assert errors == 0
    subject = _Library(home, model)
    identity = Connection(installation="a" * 64, cluster_id="b" * 64, label="Test")

    def approved_card(_: object) -> ModelCard:
        return model.card

    monkeypatch.setattr("skulk.store.sovereign_library.get_card", approved_card)
    with (
        patch.object(subject.api, "sovereign_connection", return_value=identity),
        patch.object(subject.api, "local_model_store", return_value=None),
        patch.object(subject.api, "model_store_entries", AsyncMock(return_value=[])),
        patch.object(
            subject.api,
            "managed_library_home",
            AsyncMock(side_effect=lambda: home if subject.connected else None),
        ),
    ):
        yield subject


def _request(model: LibraryModel, alias: str | None = None) -> LibraryExportRequest:
    return LibraryExportRequest(
        artifact_model_id=alias or str(model.card.model_id),
        placement_id=model.placement_id,
        target_node_id=str(_WORKER),
    )


def _worker(
    tmp_path: Path, subject: _Library, *, store_down: bool = False
) -> tuple[ModelStoreDownloader, AsyncMock, list[PeerLibraryTransfer]]:
    """A node on another machine whose store does not hold the model."""
    store = ModelStoreClient("store-host")
    inner = SimpleNamespace(
        ensure_shard=AsyncMock(side_effect=AssertionError("downloaded from the Hub"))
    )
    downloader = ModelStoreDownloader(
        inner=cast("ShardDownloader", cast("object", inner)),
        store_client=store,
        staging_config=StagingNodeConfig(node_cache_path=str(tmp_path / "worker")),
        allow_hf_fallback=True,
    )
    available = AsyncMock(
        side_effect=StoreUnreachableError("down") if store_down else None,
        return_value=False,
    )
    requested = AsyncMock(side_effect=AssertionError("store asked to download"))
    store.is_model_available = available
    store.request_and_wait_for_download = requested
    transfers: list[PeerLibraryTransfer] = []

    async def source(alias: str, card: ModelCard) -> LibraryTransfer | None:
        assert card == subject.model.card
        found = await find_peer_library(
            ["http://unrelated:1", _LIBRARY_URL],
            _request(subject.model, alias),
            subject.transport(),
        )
        if found is not None:
            transfers.append(found)
        return found

    downloader.set_library_source(source)
    return downloader, requested, transfers


def _shard(card: ModelCard) -> PipelineShardMetadata:
    return PipelineShardMetadata(
        model_card=card,
        device_rank=0,
        world_size=1,
        start_layer=0,
        end_layer=card.n_layers,
        n_layers=card.n_layers,
    )


@pytest.mark.parametrize("store_down", [False, True])
async def test_another_node_stages_from_the_library_and_then_reuses_it(
    tmp_path: Path, library: _Library, store_down: bool
) -> None:
    worker, requested, transfers = _worker(tmp_path, library, store_down=store_down)
    shard = _shard(library.model.card)

    path = await worker.ensure_shard(shard)

    assert (path / "model.gguf").read_bytes() == b"synthetic-weights"
    record = read_installed_card(path)
    assert record is not None and record.verification == "custom"
    assert len(transfers) == 1
    requested.assert_not_awaited()
    # A second start uses the staged copy even with the Library gone.
    library.connected = False
    assert await worker.ensure_shard(shard) == path
    assert len(transfers) == 1


async def test_peer_uses_external_sovereign_copy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A peer stages a copy held outside the managed journal's home."""
    for subject in _library(tmp_path, monkeypatch, "", external=True):
        worker, requested, transfers = _worker(tmp_path, subject)
        path = await worker.ensure_shard(_shard(subject.model.card))
        assert (path / "model.gguf").read_bytes() == b"synthetic-weights"
        assert len(transfers) == 1
        requested.assert_not_awaited()
        assert not (subject.home / "copies").exists()


@pytest.mark.parametrize("sidecar", ["mtp_sidecar", "assistant", "served_draft"])
async def test_companions_come_from_the_same_library(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sidecar: str
) -> None:
    for subject in _library(tmp_path, monkeypatch, sidecar):
        worker, requested, transfers = _worker(tmp_path, subject)

        await worker.ensure_shard(_shard(subject.model.card))

        assert [t.offer.artifact_role for t in transfers] == ["base", sidecar]
        helper = read_installed_card(tmp_path / "worker" / "example--helper")
        assert helper is not None and helper.artifact_role == sidecar
        assert helper.owner_model_id == str(subject.model.card.model_id)
        requested.assert_not_awaited()


@pytest.mark.parametrize(
    "change",
    [
        {"revision": "c" * 40},
        {"repository": "example/other"},
        {"artifact_role": "vision"},
        {"artifact_file": "other.gguf"},
    ],
)
async def test_a_companion_the_card_does_not_pin_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change: dict[str, str]
) -> None:
    for subject in _library(tmp_path, monkeypatch, "served_draft"):
        worker, _, transfers = _worker(tmp_path, subject)
        ask = find_peer_library

        async def substitute(alias: str, _: ModelCard) -> LibraryTransfer | None:
            found = await ask(  # noqa: B023 - one iteration
                [_LIBRARY_URL],
                _request(subject.model, alias),  # noqa: B023
                subject.transport(),  # noqa: B023
            )
            assert found is not None
            if found.offer.artifact_role != "base":
                found.offer = found.offer.model_copy(update=change)
            transfers.append(found)  # noqa: B023
            return found

        worker.set_library_source(substitute)
        # A draft helper is optional, so the approved model still loads without it.
        path = await worker.ensure_shard(_shard(subject.model.card))
        assert (path / "model.gguf").is_file()
        assert [t.offer.artifact_role for t in transfers][0] == "base"
        assert len(transfers) == 2
        assert not (tmp_path / "worker" / "example--helper").exists()


async def test_a_worker_without_an_api_finds_the_library(
    tmp_path: Path, library: _Library, monkeypatch: pytest.MonkeyPatch
) -> None:
    worker, requested, _ = _worker(tmp_path, library)
    view = State()

    async def reachable(
        topology: object, node: NodeId, *_: object, **__: object
    ) -> AsyncIterator[tuple[str, NodeId]]:
        assert topology is view.topology and node == _WORKER
        yield "library-node", library.api.node_id

    async def over_asgi(
        urls: Iterable[str], request: LibraryExportRequest
    ) -> PeerLibraryTransfer | None:
        return await find_peer_library(urls, request, library.transport())

    monkeypatch.setattr("skulk.api.library_transfer.check_reachable", reachable)
    monkeypatch.setattr("skulk.api.library_transfer.find_peer_library", over_asgi)
    worker.set_library_source(peer_library_source(_WORKER, lambda: view))

    path = await worker.ensure_shard(_shard(library.model.card))

    assert (path / "model.gguf").read_bytes() == b"synthetic-weights"
    requested.assert_not_awaited()


async def test_an_interrupted_transfer_resumes_where_it_stopped(
    tmp_path: Path, library: _Library, monkeypatch: pytest.MonkeyPatch
) -> None:
    worker, _, _ = _worker(tmp_path, library)
    original = PeerLibraryTransfer.read
    offsets: list[int] = []

    async def flaky(
        self: PeerLibraryTransfer, entry: object, offset: int
    ) -> AsyncIterator[bytes]:
        offsets.append(offset)
        async for chunk in original(self, entry, offset):  # pyright: ignore[reportArgumentType]
            if len(offsets) == 1:
                yield chunk[:5]
                raise OSError("the network dropped")
            yield chunk

    monkeypatch.setattr(PeerLibraryTransfer, "read", flaky)
    monkeypatch.setattr("skulk.store.library_source.asyncio.sleep", AsyncMock())

    path = await worker.ensure_shard(_shard(library.model.card))

    assert offsets == [0, 5]
    assert (path / "model.gguf").read_bytes() == b"synthetic-weights"


async def test_explicit_copy_disconnected_before_offer_never_requests_a_download(
    tmp_path: Path, library: _Library
) -> None:
    worker, requested, transfers = _worker(tmp_path, library)
    shard = _shard(library.model.card).model_copy(
        update={"require_sovereign_copy": True}
    )
    copies = library.home / "copies"
    disconnected = copies.rename(tmp_path / "disconnected")
    with pytest.raises(ModelNotInStoreError, match="Reconnect your Library"):
        await worker.ensure_shard(shard)
    requested.assert_not_awaited()
    assert not transfers

    disconnected.rename(copies)
    path = await worker.ensure_shard(shard)
    assert (path / "model.gguf").read_bytes() == b"synthetic-weights"
    requested.assert_not_awaited()


async def test_a_library_that_goes_away_fails_instead_of_downloading_again(
    tmp_path: Path, library: _Library, monkeypatch: pytest.MonkeyPatch
) -> None:
    worker, requested, _ = _worker(tmp_path, library)

    async def gone(*_: object) -> AsyncIterator[bytes]:
        raise OSError("no route")
        yield b""

    monkeypatch.setattr(PeerLibraryTransfer, "read", gone)
    monkeypatch.setattr("skulk.store.library_source.asyncio.sleep", AsyncMock())

    with pytest.raises(ModelNotInStoreError, match="stopped answering"):
        await worker.ensure_shard(_shard(library.model.card))
    requested.assert_not_awaited()


async def test_changed_files_are_refused_by_the_node_that_receives_them(
    tmp_path: Path, library: _Library
) -> None:
    worker, requested, _ = _worker(tmp_path, library)
    _, size, digest = library.model.files[0]
    stored = library.model.source / object_path(digest)
    stored.chmod(0o600)
    stored.write_bytes(b"x" * size)

    with pytest.raises(ModelNotInStoreError, match="do not match"):
        await worker.ensure_shard(_shard(library.model.card))
    assert not (tmp_path / "worker" / "example--recovered").exists()
    requested.assert_not_awaited()


async def test_only_the_named_node_reads_and_only_while_approved(
    library: _Library,
) -> None:
    request = _request(library.model)
    assert (
        await find_peer_library(
            [_LIBRARY_URL], request, library.transport("192.168.7.99")
        )
        is None
    )
    unknown = request.model_copy(update={"placement_id": "owner:" + "0" * 64})
    assert await find_peer_library([_LIBRARY_URL], unknown, library.transport()) is None
    transfer = await find_peer_library([_LIBRARY_URL], request, library.transport())
    assert transfer is not None
    (entry,) = transfer.offer.files
    assert b"".join([c async for c in transfer.read(entry, 0)]) == b"synthetic-weights"

    write_private(library.home / "journal.json", encode_record(Journal()))

    with pytest.raises(OSError, match="403"):
        _ = [c async for c in transfer.read(entry, 0)]
    assert await find_peer_library([_LIBRARY_URL], request, library.transport()) is None


async def test_model_store_syncing_leaves_a_library_copy_alone(
    tmp_path: Path, library: _Library
) -> None:
    worker, _, _ = _worker(tmp_path, library)
    path = await worker.ensure_shard(_shard(library.model.card))
    other = tmp_path / "worker" / "example--downloaded"
    shutil.copytree(path, other)
    (other / LIBRARY_SOURCE_MARKER).unlink()

    staged = {
        Path(item.directory).name: item
        for item in list_staged_models(tmp_path / "worker")
    }

    assert staged[path.name].from_library and staged[path.name].manifest_complete
    assert not staged[other.name].from_library
    # Model Store's host reads this field from every node before importing.
    assert staged[path.name].model_dump(mode="json", by_alias=True)["fromLibrary"]


async def test_unreadable_library_files_fail_instead_of_downloading_again(
    tmp_path: Path, library: _Library
) -> None:
    worker, requested, _ = _worker(tmp_path, library)
    _, _, digest = library.model.files[0]
    (library.model.source / object_path(digest)).unlink()

    with pytest.raises(ModelNotInStoreError, match="cannot be read"):
        await worker.ensure_shard(_shard(library.model.card))
    requested.assert_not_awaited()


async def test_sending_stops_when_the_owner_withdraws_permission(
    library: _Library, monkeypatch: pytest.MonkeyPatch
) -> None:
    permitted = [True]
    path = library.home / "large"
    path.write_bytes(b"x" * (3 * 1024 * 1024))
    grant = library.api._artifact_exports.issue_files(
        {"large": (path, path.stat().st_size)},
        target_node_id=str(_WORKER),
        authorized=lambda: permitted[0],
        lifetime_seconds=60,
    )
    request = Request(
        {
            "type": "http",
            "method": "GET",
            "path": "/",
            "query_string": b"",
            "client": (_WORKER_IP, 1),
            "headers": [(b"x-skulk-store-node", str(_WORKER).encode())],
        }
    )
    response = await library.api.read_artifact_export(grant.token, "large", request)
    body = aiter(response.body_iterator)
    assert len(await anext(body)) == 1024 * 1024

    permitted[0] = False
    later = time.monotonic() + 6
    monkeypatch.setattr("skulk.api.main.time.monotonic", lambda: later)

    with pytest.raises(RuntimeError, match="withdrawn"):
        await anext(body)


async def test_a_canceled_start_does_not_put_the_model_back(
    tmp_path: Path, library: _Library, monkeypatch: pytest.MonkeyPatch
) -> None:
    worker, _, _ = _worker(tmp_path, library)
    hashing = threading.Event()
    stopped: list[bool] = []

    def slow(
        folder: Path, canceled: Callable[[], bool]
    ) -> tuple[InstalledFileManifestEntry, ...]:
        hashing.set()
        deadline = time.monotonic() + 10
        while not canceled() and time.monotonic() < deadline:
            time.sleep(0.01)
        # A retry reuses this folder, so it must not begin before this returns.
        time.sleep(0.2)
        stopped.append(canceled())
        return build_file_manifest(folder, canceled)

    monkeypatch.setattr("skulk.store.library_source.build_file_manifest", slow)
    start = asyncio.create_task(worker.ensure_shard(_shard(library.model.card)))
    assert await asyncio.to_thread(hashing.wait, 10)
    start.cancel()
    with pytest.raises(asyncio.CancelledError):
        await start

    assert stopped == [True]
    assert not worker._staging_transfer_lock.locked()
    assert not (tmp_path / "worker" / library.model.card.model_id.normalize()).exists()


async def test_a_store_that_drops_mid_start_leaves_the_library_first(
    tmp_path: Path, library: _Library
) -> None:
    worker, _, _ = _worker(tmp_path, library)
    client = worker._store_client
    client.is_model_available = AsyncMock(return_value=True)
    dropped = AsyncMock(side_effect=StoreUnreachableError("down"))
    client.request_and_wait_for_download = dropped

    path = await worker.ensure_shard(_shard(library.model.card))

    dropped.assert_awaited()
    assert (path / LIBRARY_SOURCE_MARKER).is_file()


@pytest.mark.parametrize("staging", [False, True])
async def test_a_host_that_loads_from_the_store_keeps_library_copies_out_of_it(
    tmp_path: Path, library: _Library, monkeypatch: pytest.MonkeyPatch, staging: bool
) -> None:
    worker, requested, transfers = _worker(tmp_path, library)
    root = tmp_path / "model-store"
    root.mkdir()
    downloads = tmp_path / "downloads"
    monkeypatch.setattr("skulk.shared.constants.SKULK_MODELS_DIR", downloads)
    worker._staging_config = StagingNodeConfig(
        enabled=staging, node_cache_path=str(root)
    )
    worker._store_client._local_store_path = root
    shard = _shard(library.model.card)

    path = await worker.ensure_shard(shard)

    assert path.parent == downloads
    assert not [item for item in root.rglob("*") if item.is_file()]
    assert len(transfers) == 1
    assert await worker.ensure_shard(shard) == path
    assert len(transfers) == 1
    requested.assert_not_awaited()

    # The folder really written to is checked, not the configured cache.
    checked: list[Path] = []
    full = tmp_path / "full"

    def nearly_full(folder: Path) -> SimpleNamespace:
        checked.append(folder)
        return SimpleNamespace(free=MINIMUM_STAGING_FREE_DISK_BYTES)

    monkeypatch.setattr("skulk.shared.constants.SKULK_MODELS_DIR", full)
    with monkeypatch.context() as disk:
        disk.setattr("skulk.store.model_store_client.shutil.disk_usage", nearly_full)
        with pytest.raises(ModelNotInStoreError, match="too little free disk"):
            await worker.ensure_shard(shard)
    assert checked == [full]

    monkeypatch.setattr("skulk.shared.constants.SKULK_MODELS_DIR", root)
    with pytest.raises(ModelNotInStoreError, match="outside Model Store"):
        await worker.ensure_shard(shard)
    # That matters only for a Library copy; other models still download.
    library.connected = False
    ordinary = "store asked to download" if staging else "downloaded from the Hub"
    with pytest.raises(AssertionError, match=ordinary):
        await worker.ensure_shard(shard)


async def test_a_stalled_store_does_not_hold_up_sovereign(library: _Library) -> None:
    answer = asyncio.Event()

    async def stalled() -> list[dict[str, object]]:
        await answer.wait()
        return []

    entries = AsyncMock(side_effect=stalled)
    placement = library.api._sovereign
    assert placement is not None
    with (
        patch.object(library.api, "model_store_entries", entries),
        patch.object(DesktopConnection, "poll", AsyncMock()) as poll,
    ):
        for _ in range(2):
            began = time.monotonic()
            await placement._poll()
            assert time.monotonic() - began < 1.5
        assert poll.await_count == 2
        entries.assert_awaited_once()
        # Nothing may start until the store has said which names are taken.
        assert placement._lookup is None
        answer.set()
        await placement._poll()
        assert placement._lookup is not None


async def test_a_name_on_a_disconnected_store_drive_stays_taken(tmp_path: Path) -> None:
    root = tmp_path / "store"
    folder = root / "org--model"
    folder.mkdir(parents=True)
    (folder / "model.gguf").write_bytes(b"weights")
    store = ModelStore(root, recover_installed_cards=False)
    store.register_model("org/model", folder, ["model.gguf"], 7)
    shutil.rmtree(folder)

    async with TestServer(
        ModelStoreServer(store, host="127.0.0.1", port=0)._app
    ) as server:
        port = server.make_url("/").port
        assert port is not None
        client = ModelStoreClient("127.0.0.1", port)
        assert await client.fetch_registry(raise_on_error=True) == []
        entries = await client.fetch_registry(
            include_unavailable=True, raise_on_error=True
        )

    lookup = store_registry_lookup(entries)
    assert lookup("org/model") == StoredArtifact(None)
    assert lookup("org/free") is None


async def test_a_long_start_stays_observable_and_an_ended_one_can_restart(
    library: _Library, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = [1000.0]
    live = Progress(state="starting", instance_id="4" * 64)
    submitted: list[str] = []

    async def place(_: LibraryModel, operation: str) -> Progress:
        submitted.append(operation)
        return live

    async def observe(_: str) -> Progress:
        return live

    connection = Connection(installation="a" * 64, cluster_id="b" * 64, label="Test")
    session = LibrarySession(
        connection,
        grant=lambda: connection,
        locate=lambda _: library.model.owner_copy,
        place=place,
        observe=observe,
        eligible=lambda _: True,
    )
    monkeypatch.setattr(
        "skulk.store.sovereign_session.time",
        SimpleNamespace(monotonic=lambda: clock[0]),
    )

    async def send(operation: str, action: str, **body: object) -> dict[str, object]:
        message = {
            "version": "sovereign.skulk.v1",
            "action": action,
            "operation_id": operation * 64,
            **body,
        }
        reply = await session.exchange(json.dumps(message).encode())
        return cast("dict[str, object]", json.loads(reply))

    async def inspect(operation: str) -> dict[str, object]:
        return await send(
            operation,
            "inspect",
            cluster_id="b" * 64,
            selection=library.model.identity.model_dump(mode="json"),
        )

    review = await inspect("1")
    assert review["state"] == "approval_required"
    target = review["target"]
    assert (await send("1", "approve", target=target))["state"] == "starting"

    clock[0] += 3 * 3600
    assert (await send("1", "observe", target=target))["state"] == "starting"
    assert (await inspect("2"))["state"] == "starting"

    async def diagnose(op: str, instance: str) -> dict[str, object]:
        return await send(op, "diagnose", target=target, instance_id=instance * 64)

    assert (await diagnose("1", "4"))["state"] == "unavailable"
    live = Progress(state="failed", instance_id="4" * 64, reason=LoadFailure.PROJECTOR)
    failed = await send("1", "observe", target=target)
    assert failed["state"] == "failed" and "reason" not in failed
    assert (await diagnose("1", "4"))["reason"] == "unsupported_projector"
    assert (await diagnose("1", "5"))["state"] == "unavailable"
    assert (await diagnose("7", "4"))["state"] == "unavailable"
    assert (await inspect("3"))["state"] == "approval_required"
    live = Progress(state="starting", instance_id="5" * 64)
    assert (await send("3", "approve", target=target))["state"] == "starting"
    assert submitted == ["1" * 64, "3" * 64]
