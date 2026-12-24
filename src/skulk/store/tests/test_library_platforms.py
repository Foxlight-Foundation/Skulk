"""What every platform does with a Library, Windows included.

A Windows computer cannot hold the Library. It can search before one exists, and
its Model Store can receive a model that another computer prepared.
"""

from __future__ import annotations

import asyncio
import threading
from collections.abc import AsyncGenerator, Iterator, Mapping
from pathlib import Path

import pytest
from aiohttp.test_utils import TestServer
from anyio import Path as AsyncPath
from foxlight_model_preservation.models import Manifest, PreservationError
from foxlight_model_preservation.registry_proof import ProofMode
from foxlight_model_preservation.signing import load_key

from skulk.shared.models import model_cards
from skulk.shared.models.model_cards import ModelCard
from skulk.store import (
    library_browse,
    library_store,
    model_store_client,
    preservation_live,
)
from skulk.store.installed_cards import verify_installed_card, write_installed_card
from skulk.store.library_browse import LibraryBrowse, receive_browse
from skulk.store.library_store import (
    PreparedFile,
    StoreRestore,
    StoreRestoreRequest,
    fetch_prepared,
    local_fetch,
    prepared_files,
    remote_view,
    staged_record_matches,
    store_snapshot,
)
from skulk.store.model_store import ModelStore, StoreRegistryIndex
from skulk.store.model_store_client import ModelStoreClient
from skulk.store.model_store_server import ModelStoreServer
from skulk.store.preservation import recover_home
from skulk.store.preservation_export import preserve_installed
from skulk.store.preservation_journal import PreservationHostError
from skulk.store.sovereign_find import FindRequest
from skulk.store.tests.test_preservation_export import make_preservation_installation


@pytest.fixture(autouse=True)
def isolated_catalog(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Keep the restored card out of other tests."""
    for name in (
        "_card_cache",
        "_installed_card_cache",
        "_installed_card_mutation_versions",
        "_installed_current_registry_ids",
    ):
        monkeypatch.setattr(model_cards, name, {})
    monkeypatch.setattr(model_cards, "_installed_card_cache_version", 0)
    yield


def control(action: str, **values: str) -> FindRequest:
    return FindRequest.model_validate(
        {
            "schema_version": "sovereign.find.v1",
            "owner_id": "a" * 64,
            "action": action,
            "input": values,
        }
    )


@pytest.mark.asyncio
async def test_find_works_before_a_library_exists(tmp_path: Path) -> None:
    root = tmp_path / "data" / "library-browse"
    browse = LibraryBrowse(root)
    page = await browse.request(control("find-page"))
    assert page["source_choice_pending"] is True
    _ = await browse.request(control("browse-sources", choice="all"))
    with pytest.raises(PreservationHostError, match="library_not_configured"):
        _ = await browse.request(control("plan", kind="receive"))
    await browse.close()
    # The choice survives a restart, and is what a new Library receives.
    again = LibraryBrowse(root)
    assert (await again.request(control("find-page")))["source_choice_pending"] is False
    async with again.shared_files() as files:
        assert files and all(path.is_file() for path in files.values())
    await again.discard()
    assert not root.exists()


@pytest.mark.asyncio
@pytest.mark.parametrize("side", ["offer", "receive"])
async def test_stopping_a_search_handoff_leaves_no_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, side: str
) -> None:
    started, release = threading.Event(), threading.Event()

    def slow(folder: Path) -> dict[str, Path]:
        """Keep writing after the caller was cancelled."""
        started.set()
        _ = release.wait(10)
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "late.json").write_text("{}")
        return {}

    root = tmp_path / "data"
    root.mkdir()
    browse = LibraryBrowse(root)
    if side == "offer":
        monkeypatch.setattr(browse, "_copy", slow)
    else:
        monkeypatch.setattr(library_browse, "_restore_links", slow)
        monkeypatch.setattr(library_browse, "shareable", bool)
    source = tmp_path / "choices.json"
    source.write_text("{}")
    offered = (PreparedFile(path="choices.json", size_bytes=2),)

    async def hand_over() -> None:
        if side == "offer":
            async with browse.shared_files():
                pass
        else:
            _ = await receive_browse(
                root, offered, local_fetch({"choices.json": source})
            )

    task = asyncio.create_task(hand_over())
    assert await asyncio.to_thread(started.wait, 10)
    _ = task.cancel()
    await asyncio.sleep(0.05)
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    await asyncio.sleep(0.1)
    assert not list(root.iterdir())


def prepared(tmp_path: Path) -> tuple[StoreRestoreRequest, dict[str, Path]]:
    """Prepare one saved model as the Library's computer would."""
    installed = make_preservation_installation(tmp_path / "library", "assistant")
    manifest_id = preserve_installed(
        installed.primary, installed.archive, (load_key(installed.key, None),)
    )
    home = tmp_path / "library" / "work" / "home"
    home.parent.mkdir()
    _ = recover_home(
        installed.archive,
        manifest_id,
        installed.trust,
        home,
        accept_owner_capture=True,
        private_parent=True,
    )
    files = prepared_files(home)
    return StoreRestoreRequest(
        job_id="b" * 64,
        source_node_id="library-node",
        capability_token="unused",
        files=tuple(
            PreparedFile(path=name, size_bytes=path.stat().st_size)
            for name, path in files.items()
        ),
        manifest_id=manifest_id,
        trust=installed.trust,
        historical=False,
        deletions={},
        existing_companions={},
    ), files


def received_from(files: dict[str, Path], store_path: str) -> Path:
    """Find one prepared model's folder on the Library's computer."""
    return files["model-store/registry.json"].parent / store_path


@pytest.mark.asyncio
async def test_the_model_store_publishes_a_model_prepared_elsewhere(
    tmp_path: Path,
) -> None:
    request, files = await asyncio.to_thread(prepared, tmp_path)
    (tmp_path / "store").mkdir()
    store = ModelStore(tmp_path / "store")
    restore = StoreRestore(store, tmp_path / "cards", request)
    await restore.run(local_fetch(files))
    entries = store.list_models()
    assert {entry.model_id for entry in entries} == {
        "example/base",
        "example/companion",
    }
    for entry in entries:
        path = store.get_store_path(entry.model_id)
        assert path is not None and entry.installed_card is not None
        assert verify_installed_card(path, entry.installed_card, verify_hashes=True)
    assert len(list((tmp_path / "cards").glob("*.toml"))) == 1
    # The Library's computer can read this store's index, whatever system wrote
    # it, and so can this store after a restart.
    again = ModelStore(store.store_path)
    view = remote_view(tmp_path / "view", store_snapshot(again))
    assert len(view.entries) == 2
    for entry in view.entries:
        assert entry.store_path.startswith(".recoveries/")
        assert "\\" not in "".join((entry.store_path, *entry.files))
        assert view.path(entry.model_id) is not None
    assert not (store.store_path / ".library-restores").exists()


@pytest.mark.asyncio
async def test_a_model_can_be_copied_from_a_store_on_any_system(
    tmp_path: Path,
) -> None:
    installed = await asyncio.to_thread(
        make_preservation_installation, tmp_path / "computer", "assistant"
    )
    store = ModelStore(installed.primary.parent)
    entry = store.get_entry("example/base")
    assert entry is not None
    app = ModelStoreServer(store, host="127.0.0.1", port=0)._app  # pyright: ignore[reportPrivateUsage]
    async with TestServer(app) as server:
        port = server.make_url("/").port
        assert port is not None
        client = ModelStoreClient("127.0.0.1", port)
        names = await client._fetch_file_list(  # pyright: ignore[reportPrivateUsage]
            entry.model_id, entry.source_revision
        )
        assert ".skulk/installed-card.json" in names
        assert not any("\\" in name for name in names)
        staged = await client.stage_shard(
            entry.model_id, tmp_path, None, entry.source_revision, create_root=False
        )
    assert staged_record_matches(staged, entry)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "step", ["_write_staged_source_revision_staging", "_staged_bytes"]
)
async def test_stopping_a_copy_waits_for_its_file_work(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, step: str
) -> None:
    installed = await asyncio.to_thread(
        make_preservation_installation, tmp_path / "computer", "assistant"
    )
    store = ModelStore(installed.primary.parent)
    entry = store.get_entry("example/base")
    assert entry is not None
    started, release, ended = threading.Event(), threading.Event(), threading.Event()

    def stalled(*_values: object, **_options: object) -> None:
        started.set()
        _ = release.wait(10)
        ended.set()

    monkeypatch.setattr(model_store_client, step, stalled)
    app = ModelStoreServer(store, host="127.0.0.1", port=0)._app  # pyright: ignore[reportPrivateUsage]
    async with TestServer(app) as server:
        port = server.make_url("/").port
        assert port is not None
        client = ModelStoreClient("127.0.0.1", port)
        task = asyncio.create_task(
            client.stage_shard(
                entry.model_id, tmp_path, None, entry.source_revision, create_root=False
            )
        )
        assert await asyncio.to_thread(started.wait, 20)
        # Pressing Stop and then quitting Skulk cancels more than once.
        for _ in range(3):
            _ = task.cancel()
            await asyncio.sleep(0.05)
            # The caller deletes this folder next, so nothing may still use it.
            assert not task.done()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert ended.is_set()


@pytest.mark.asyncio
async def test_a_restore_can_be_stopped_until_it_commits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    request, files = await asyncio.to_thread(prepared, tmp_path)
    (tmp_path / "store").mkdir()
    store = ModelStore(tmp_path / "store")
    restore = StoreRestore(store, tmp_path / "cards", request)
    started, release = threading.Event(), threading.Event()

    def slow(*_values: object) -> None:
        started.set()
        _ = release.wait(10)

    # Checking companions that are already installed hashes every byte.
    monkeypatch.setattr(library_store, "validate_existing_recovery", slow)
    task = asyncio.create_task(restore.run(local_fetch(files)))
    assert await asyncio.to_thread(started.wait, 20)
    assert not restore.publishing
    _ = task.cancel()
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert not store.list_models()


@pytest.mark.asyncio
async def test_a_restore_can_be_stopped_while_its_card_is_checked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    request, files = await asyncio.to_thread(prepared, tmp_path)
    (tmp_path / "store").mkdir()
    store = ModelStore(tmp_path / "store")
    restore = StoreRestore(store, tmp_path / "cards", request)
    reading = asyncio.Event()

    async def waiting(_path: object) -> ModelCard:
        reading.set()
        await asyncio.Event().wait()
        raise AssertionError("never released")

    monkeypatch.setattr(ModelCard, "load_from_path", staticmethod(waiting))
    task = asyncio.create_task(restore.run(local_fetch(files)))
    await asyncio.wait_for(reading.wait(), 20)
    assert not restore.publishing
    _ = task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert not store.list_models()

    monkeypatch.undo()
    await restore.run(local_fetch(files))
    assert restore.publishing and store.list_models()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "change",
    [
        "absolute path",
        "outside path",
        "other folder",
        "size",
        "files",
        "projector",
        "record digest",
        "record quantization",
        "record file",
    ],
)
async def test_an_index_that_differs_from_the_signed_copy_is_refused(
    tmp_path: Path, change: str
) -> None:
    request, files = await asyncio.to_thread(prepared, tmp_path)
    (tmp_path / "store").mkdir()
    store = ModelStore(tmp_path / "store")
    path = files["model-store/registry.json"]
    index = StoreRegistryIndex.model_validate_json(path.read_text())
    alias, entry = next(
        (alias, entry)
        for alias, entry in index.entries.items()
        if entry.installed_card is not None
        and entry.installed_card.artifact_role == "base"
    )
    received = store.store_path / ".library-restores" / request.job_id / "model-store"
    update: Mapping[str, object] = {
        "absolute path": {"store_path": str(received / entry.store_path)},
        "outside path": {"store_path": f"../model-store/{entry.store_path}"},
        "other folder": {"store_path": "elsewhere"},
        "size": {"total_bytes": entry.total_bytes + 1},
        "files": {"files": [*entry.files, "extra.bin"]},
        "projector": {"repo_has_projector": True},
        "record digest": {"manifest_sha256": "0" * 64},
        "record quantization": {"quantization": "other"},
        "record file": {"artifact_file": "other.gguf"},
    }[change]
    if change.startswith("record "):
        # Its own record agrees, so that only the signed copy can tell.
        record = entry.installed_card
        assert record is not None
        record = record.model_copy(update=update)
        write_installed_card(received_from(files, entry.store_path), record)
        update = {"installed_card": record}
    changed = {**index.entries, alias: entry.model_copy(update=update)}
    path.write_text(index.model_copy(update={"entries": changed}).model_dump_json())
    if change == "other folder":
        # Move the files too, so that only the signed copy can tell.
        moved = {
            name.replace(
                f"model-store/{entry.store_path}/", "model-store/elsewhere/"
            ): source
            for name, source in files.items()
        }
        files = moved
    request = request.model_copy(
        update={
            "files": tuple(
                PreparedFile(path=name, size_bytes=source.stat().st_size)
                for name, source in files.items()
            )
        }
    )
    with pytest.raises(PreservationError, match="canonical|portable|signed files"):
        await StoreRestore(store, tmp_path / "cards", request).run(local_fetch(files))
    assert not store.list_models()
    assert not (store.store_path / ".library-restores").exists()


@pytest.mark.asyncio
async def test_a_proof_that_expires_during_the_card_reads_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    request, files = await asyncio.to_thread(prepared, tmp_path)
    (tmp_path / "store").mkdir()
    store = ModelStore(tmp_path / "store")
    real = ModelCard.load_from_path
    inspect = preservation_live.inspect_verified_manifest
    expired = False

    async def slow(path: AsyncPath) -> ModelCard:
        nonlocal expired
        expired = True
        return await real(path)

    def checked(manifest: Manifest, manifest_id: str, mode: ProofMode) -> object:
        if expired:
            raise PreservationError("the registry proof expired")
        return inspect(manifest, manifest_id, mode)

    monkeypatch.setattr(ModelCard, "load_from_path", staticmethod(slow))
    monkeypatch.setattr(preservation_live, "inspect_verified_manifest", checked)
    restore = StoreRestore(store, tmp_path / "cards", request)
    with pytest.raises(PreservationError, match="expired"):
        await restore.run(local_fetch(files))
    assert not restore.publishing and not store.list_models()


@pytest.mark.asyncio
async def test_stopping_during_a_stalled_write_keeps_the_event_loop_free(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    started, release = threading.Event(), threading.Event()
    real = asyncio.to_thread

    async def stalled(work: object, *values: object) -> object:
        if getattr(work, "__name__", "") != "write":
            assert callable(work)
            return await real(work, *values)

        def write() -> object:
            started.set()
            _ = release.wait(10)
            assert callable(work)
            return work(*values)

        return await real(write)

    async def fetch(_file: PreparedFile, _offset: int) -> AsyncGenerator[bytes]:
        yield b"block"

    monkeypatch.setattr(library_store.asyncio, "to_thread", stalled)
    file = PreparedFile(path="model.bin", size_bytes=5)
    task = asyncio.create_task(fetch_prepared(tmp_path / "model.bin", file, fetch))
    assert await real(started.wait, 10)
    _ = task.cancel()
    await asyncio.sleep(0.05)
    # Still waiting for the drive, while this loop keeps running.
    assert not task.done()
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert (tmp_path / "model.bin").read_bytes() == b"block"
