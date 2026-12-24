"""Save from and restore to a Model Store on another computer, end to end.

Two nodes run over real HTTP: one holds the Library, the other the Model Store.
Neither has the other's folder. Set ``SKULK_TEST_LIBRARY_DRIVE`` to a folder on
a mounted external or network drive to keep the Library there instead.
"""

from __future__ import annotations

import asyncio
import os
import shutil
import sys
import tempfile
import threading
from collections.abc import AsyncGenerator, AsyncIterator, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path
from socket import socket
from typing import Literal, cast

import httpx
import pytest
import uvicorn
from aiohttp.test_utils import TestServer
from fastapi import FastAPI, Request
from foxlight_model_preservation import storage
from foxlight_model_preservation.assurance import RetainedCard
from foxlight_model_preservation.signing import load_key

from skulk.api.library_store import PeerModelStore, create_library_store_router
from skulk.api.main import API
from skulk.shared.types.common import NodeId
from skulk.store import library_store, preservation_export, preservation_host
from skulk.store.installed_cards import (
    build_file_manifest,
    manifest_sha256,
    verify_installed_card,
    write_installed_card,
)
from skulk.store.library_choice import LibraryChoice, LibraryResolution
from skulk.store.library_host import LibraryHost
from skulk.store.library_store import (
    PreparedFile,
    Progress,
    RestoreHandoff,
    StoreEvidence,
    StoreSnapshot,
    StoreView,
    fetch_prepared,
    keep_evidence,
    remote_view,
)
from skulk.store.model_store import ModelStore, StoreModelEntry
from skulk.store.model_store_client import ModelStoreClient
from skulk.store.model_store_server import ModelStoreServer
from skulk.store.peer_exports import ArtifactExportManager
from skulk.store.preservation_contracts import (
    PreservationJob,
    PreservationPlanRequest,
    PreservationStart,
)
from skulk.store.preservation_export import preserve_installed
from skulk.store.preservation_host import PreservationHost
from skulk.store.preservation_journal import PreservationHostError
from skulk.store.preservation_live import recovered_index, validate_prepared_home
from skulk.store.preservation_provenance import retained_recovery_card
from skulk.store.tests.test_library_recovery import wait_job
from skulk.store.tests.test_preservation_export import (
    Role,
    make_preservation_installation,
)

LIBRARY, STORE = NodeId("library-node"), NodeId("store-node")
_WATCHED: dict[str, list[str]] = {}


def _audit(event: str, arguments: tuple[object, ...]) -> None:
    if not _WATCHED or threading.current_thread() is not threading.main_thread():
        return
    if (event == "open" or event.startswith(("os.", "shutil."))) and arguments:
        for folder, seen in tuple(_WATCHED.items()):
            if str(arguments[0]).startswith(folder):
                seen.append(f"{event} {arguments[0]}")


def watch_main_thread(folder: Path) -> list[str]:
    """Collect file work below ``folder`` that would block the whole node."""
    if not _WATCHED:
        sys.addaudithook(_audit)
    return _WATCHED.setdefault(str(folder), [])


@asynccontextmanager
async def serve(app: FastAPI) -> AsyncIterator[str]:
    """Run one node's API on a loopback port."""
    listener = socket()
    listener.bind(("127.0.0.1", 0))
    port = cast(int, listener.getsockname()[1])
    server = uvicorn.Server(uvicorn.Config(app, log_level="error"))
    task = asyncio.create_task(server.serve([listener]))
    try:
        while not server.started:
            await asyncio.sleep(0.01)
        yield f"http://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        await task


@pytest.fixture(autouse=True)
def isolated_catalog(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Keep cards registered by a restore out of other tests."""
    from skulk.shared.models import model_cards

    for name in (
        "_card_cache",
        "_installed_card_cache",
        "_installed_card_mutation_versions",
        "_installed_current_registry_ids",
    ):
        monkeypatch.setattr(model_cards, name, {})
    monkeypatch.setattr(model_cards, "_installed_card_cache_version", 0)
    yield


class Cluster:
    """The two computers and the connection between them."""

    def __init__(self, root: Path, store: ModelStore) -> None:
        self.root = root
        self.store = store
        self.online = True
        mounted = os.environ.get("SKULK_TEST_LIBRARY_DRIVE")
        base = Path(tempfile.mkdtemp(dir=mounted)) if mounted else root / "drive"
        base.mkdir(exist_ok=True)
        self.drive = base / "Sovereign Library"
        self.store_url = ""
        self.library_url = ""
        self.store_port = 0
        self.exports = ArtifactExportManager()
        self.library = LibraryHost(
            root / "library-data" / "preservation",
            LibraryChoice(root / "library-data" / "library-host.json", "library"),
            lambda: None,
        )
        self.library.remote_store = PeerModelStore(
            LIBRARY,
            self.exports,
            client=lambda: ModelStoreClient("127.0.0.1", self.store_port),
            host=self.find_store,
        )

    async def find_store(self) -> tuple[NodeId, str] | None:
        return (STORE, self.store_url) if self.online else None

    async def owner(self) -> PreservationHost:
        return await self.library.owner()

    async def run(self, kind: str, operation: str, **selection: str) -> PreservationJob:
        """Plan and finish one job through the ordinary controls."""
        owner = await self.owner()
        location = (await owner.page()).default_location_id
        assert location is not None
        plan = await owner.plan(
            PreservationPlanRequest.model_validate(
                {"kind": kind, "location_id": location, **selection}
            )
        )
        job = owner.start(
            PreservationStart(
                plan_id=plan.plan_id,
                operation_id=operation,
                accept_owner_capture=plan.requires_owner_acceptance,
                allow_repository_code=plan.requires_code_permission,
                restore_deleted=bool(plan.deleted_aliases),
            )
        )
        await wait_job(owner, job.job_id)
        return owner.journal.job(job.job_id)


@asynccontextmanager
async def cluster(root: Path, role: Role = "assistant") -> AsyncIterator[Cluster]:
    """Start both computers with one installed model and an empty Library."""
    installed = make_preservation_installation(root / "store-computer", role)
    store = ModelStore(installed.primary.parent)
    both = Cluster(root, store)

    async def library_url(node_id: NodeId) -> str | None:
        return both.library_url if node_id == LIBRARY else None

    def admit(_request: Request) -> None:
        return None

    def admit_source(_request: Request, node_id: str) -> None:
        assert node_id == str(LIBRARY)

    store_app = FastAPI()
    store_app.include_router(
        create_library_store_router(
            STORE,
            lambda: store,
            root / "store-cards",
            authorize_read=admit,
            authorize_source=admit_source,
            library_url=library_url,
        )
    )
    # The real export route, with only its caller-address check replaced.
    api = object.__new__(API)
    api._artifact_exports = both.exports  # pyright: ignore[reportPrivateUsage]
    api._require_artifact_export_target = admit_source_node  # type: ignore[method-assign]
    library_app = FastAPI()
    library_app.get("/store/internal/exports/{capability_token}/{relative_path:path}")(
        api.read_artifact_export
    )
    files = TestServer(ModelStoreServer(store, host="127.0.0.1", port=0)._app)  # pyright: ignore[reportPrivateUsage]
    async with serve(store_app) as store_url, serve(library_app) as url, files:
        both.store_url, both.library_url = store_url, url
        port = files.make_url("/").port
        assert port is not None
        both.store_port = port
        review = await both.library.review("Library Mac", path=str(both.drive))
        _ = await both.library.create(
            review.review_id, "Library Mac", LibraryResolution(state="unconfigured")
        )
        try:
            yield both
        finally:
            await both.library.stop()


def admit_source_node(_request: Request, node_id: str) -> None:
    """Only the store's node may read a prepared model."""
    assert node_id == str(STORE)


async def cleaned(both: Cluster) -> bool:
    """Whether both computers delete their temporary files once a job ended."""
    folders = (both.drive / ".incoming", both.store.store_path / ".library-restores")
    for _ in range(200):
        if not any(folder.exists() for folder in folders):
            return True
        await asyncio.sleep(0.025)
    return False


@pytest.mark.asyncio
@pytest.mark.parametrize("role", ["none", "assistant", "projector"])
async def test_save_then_restore_across_two_computers(
    tmp_path: Path, role: Role
) -> None:
    async with cluster(tmp_path, role) as both:
        # A stalled external or network drive must never stop the whole node.
        touched = watch_main_thread(both.drive)
        owner = await both.owner()
        model = next(
            item
            for item in (await owner.page()).models
            if item.model_id == "example/base"
        )
        saved = await both.run(
            "preserve",
            "save",
            model_id=model.model_id,
            generation_id=model.generation_id,
        )
        assert saved.state == "succeeded" and saved.copy_id is not None, saved
        assert await cleaned(both)
        # No model bytes were left on the Library computer's system drive.
        private = both.library.root
        assert not any(private.rglob("*.gguf")) and not any(
            private.rglob("*.safetensors")
        )
        names = {entry.model_id for entry in both.store.list_models()}
        for name in names:
            # Deleting a model also deletes the companions it owns.
            _ = await asyncio.to_thread(both.store.delete_model, name)
        assert not both.store.list_models()
        restored = await both.run("recover", "restore", copy_id=saved.copy_id)
        assert restored.state == "succeeded", restored
        assert await cleaned(both)
        entries = both.store.list_models()
        assert {entry.model_id for entry in entries} == names
        for entry in entries:
            path = both.store.get_store_path(entry.model_id)
            assert path is not None and entry.installed_card is not None
            assert verify_installed_card(path, entry.installed_card, verify_hashes=True)
        assert not touched


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["altered weights", "added file", "altered card"])
async def test_files_that_differ_from_the_signed_copy_are_never_published(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    async with cluster(tmp_path) as both:
        model = next(
            item
            for item in (await (await both.owner()).page()).models
            if item.model_id == "example/base"
        )
        saved = await both.run(
            "preserve",
            "save",
            model_id=model.model_id,
            generation_id=model.generation_id,
        )
        for entry in both.store.list_models():
            _ = await asyncio.to_thread(both.store.delete_model, entry.model_id)
        real = PeerModelStore.restore

        def tamper(home: Path) -> None:
            """Change the model and make its unsigned records agree."""
            if change == "altered card":
                (card,) = (home / "custom_model_cards").glob("*.toml")
                text = card.read_text()
                card.write_text('family = "other"\n' + text)
                validate_prepared_home(home)
                return
            index = recovered_index(home)
            entry = index.entries["example/base"]
            record = entry.installed_card
            assert record is not None
            folder = home / "model-store" / entry.store_path
            if change == "added file":
                (folder / "modeling_extra.py").write_text("raise SystemExit")
            else:
                weights = max(record.files, key=lambda file: file.size_bytes)
                data = bytearray((folder / weights.path).read_bytes())
                data[-1] ^= 1
                _ = (folder / weights.path).write_bytes(data)
            files = build_file_manifest(folder)
            record = record.model_copy(
                update={"files": files, "manifest_sha256": manifest_sha256(files)}
            )
            write_installed_card(folder, record)
            entries = {
                **index.entries,
                entry.model_id: entry.model_copy(update={"installed_card": record}),
            }
            _ = (home / "model-store" / "registry.json").write_text(
                index.model_copy(update={"entries": entries}).model_dump_json()
            )
            validate_prepared_home(home)

        async def altered(
            peer: PeerModelStore, handoff: RestoreHandoff, progress: Progress
        ) -> None:
            tamper(handoff.home)
            await real(peer, handoff, progress)

        monkeypatch.setattr(PeerModelStore, "restore", altered)
        restored = await both.run("recover", "restore", copy_id=saved.copy_id or "")
        assert restored.state != "succeeded" and restored.error_code, restored
        assert not both.store.list_models() and await cleaned(both)


@pytest.mark.asyncio
@pytest.mark.parametrize("intact", [True, False])
async def test_a_restored_model_keeps_its_original_proof_when_saved_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, intact: bool
) -> None:
    async with cluster(tmp_path) as both:
        owner = await both.owner()

        async def save(operation: str) -> PreservationJob:
            model = (await owner.page()).models[0]
            return await both.run(
                "preserve",
                operation,
                model_id=model.model_id,
                generation_id=model.generation_id,
            )

        saved = await save("save")
        for entry in both.store.list_models():
            _ = await asyncio.to_thread(both.store.delete_model, entry.model_id)
        restored = await both.run("recover", "restore", copy_id=saved.copy_id or "")
        assert restored.state == "succeeded", restored
        base = next(
            entry
            for entry in both.store.list_models()
            if entry.model_id == "example/base"
        )
        path = both.store.get_store_path(base.model_id)
        assert path is not None and base.installed_card is not None
        original = retained_recovery_card(path, base.installed_card)
        assert original is not None
        if not intact:
            # Saving must read this evidence, so altering it has to be noticed.
            envelope = path.parent.parent / "preservation" / "envelope.json"
            _ = envelope.write_text("{}")
        found: list[RetainedCard | None] = []
        real = keep_evidence

        def keep(work: Path, evidence: StoreEvidence) -> None:
            real(work, evidence)
            assert base.installed_card is not None
            if intact:
                found.append(
                    retained_recovery_card(
                        work / "source" / path.name, base.installed_card
                    )
                )

        monkeypatch.setattr(preservation_host, "keep_evidence", keep)
        again = await save("save-again")
        assert (again.state == "succeeded") is intact, again
        assert found == ([original] if intact else [])
        assert await cleaned(both)


@pytest.mark.asyncio
async def test_a_crashed_restore_never_keeps_the_store_full(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with cluster(tmp_path) as both:
        remote = cast(PeerModelStore, both.library.remote_store)
        left = both.store.store_path / ".library-restores" / "crashed" / "weights"
        left.parent.mkdir(parents=True)
        _ = left.write_bytes(b"half a model")
        _ = await remote.snapshot()
        assert not left.parent.parent.exists()

        # Reading the store again must not touch a restore that is running.
        owner = await both.owner()
        model = (await owner.page()).models[0]
        saved = await both.run(
            "preserve",
            "save",
            model_id=model.model_id,
            generation_id=model.generation_id,
        )
        for entry in both.store.list_models():
            _ = await asyncio.to_thread(both.store.delete_model, entry.model_id)
        real = library_store.flush_tree
        asked: list[int] = []

        def flush(home: Path) -> None:
            url = both.store_url + "/store/internal/library-store"
            asked.append(httpx.get(url, trust_env=False).status_code)
            assert home.is_dir()
            real(home)

        monkeypatch.setattr(library_store, "flush_tree", flush)
        restored = await both.run("recover", "restore", copy_id=saved.copy_id or "")
        assert restored.state == "succeeded" and asked == [200], restored


@pytest.mark.asyncio
async def test_saved_copies_stay_listed_while_the_store_is_offline(
    tmp_path: Path,
) -> None:
    async with cluster(tmp_path) as both:
        owner = await both.owner()
        model = (await owner.page()).models[0]
        saved = await both.run(
            "preserve",
            "save",
            model_id=model.model_id,
            generation_id=model.generation_id,
        )
        both.online = False
        cast(PeerModelStore, both.library.remote_store)._snapshot = None  # pyright: ignore[reportPrivateUsage]
        page = await owner.page()
        assert page.models == () and len(page.copies) == 1
        with pytest.raises(PreservationHostError, match="model_store_unreachable"):
            _ = await both.run("recover", "restore", copy_id=saved.copy_id or "")
        checked = await both.run("check", "check", copy_id=saved.copy_id or "")
        assert checked.state == "succeeded", checked


@pytest.mark.asyncio
async def test_a_store_that_fills_up_refuses_and_keeps_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with cluster(tmp_path) as both:
        owner = await both.owner()
        model = (await owner.page()).models[0]
        saved = await both.run(
            "preserve",
            "save",
            model_id=model.model_id,
            generation_id=model.generation_id,
        )
        for entry in both.store.list_models():
            _ = await asyncio.to_thread(both.store.delete_model, entry.model_id)
        real = shutil.disk_usage

        class Full:
            free = 0

        def usage(path: Path | int) -> object:
            # Only the store's own check at fetch time sees the full drive.
            full = path == both.store.store_path and reviewed
            return Full if full else real(path)

        reviewed = False
        monkeypatch.setattr("skulk.store.library_store.shutil.disk_usage", usage)
        plan = await owner.plan(
            PreservationPlanRequest(
                kind="recover",
                location_id=(await owner.page()).default_location_id or "",
                copy_id=saved.copy_id,
            )
        )
        reviewed = True
        job = owner.start(
            PreservationStart(
                plan_id=plan.plan_id,
                operation_id="restore",
                accept_owner_capture=plan.requires_owner_acceptance,
                restore_deleted=True,
            )
        )
        await wait_job(owner, job.job_id)
        ended = owner.journal.job(job.job_id)
        assert ended.state == "interrupted", ended
        assert ended.error_code == "insufficient_space"
        assert not both.store.list_models() and await cleaned(both)


def test_a_drive_that_disappears_during_the_snapshot_leaves_nothing_underneath(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    installed = make_preservation_installation(tmp_path / "drive", "assistant")
    drive, moved = tmp_path / "drive", tmp_path / "unplugged"
    work = drive / "work"
    work.mkdir()
    real = storage.open_file

    def unplugging(root: int, path: str, *, write: bool = False) -> object:
        # The first file has just been moved into the snapshot.
        if not moved.exists():
            _ = drive.rename(moved)
            drive.mkdir()
        return real(root, path, write=write)

    monkeypatch.setattr(preservation_export, "open_file", unplugging)
    with pytest.raises((OSError, ValueError)):
        _ = preserve_installed(
            installed.primary,
            installed.archive,
            (load_key(installed.key, None),),
            snapshot_parent=work,
            consume_source=True,
        )
    assert moved.exists() and not list(drive.iterdir())


@pytest.mark.asyncio
@pytest.mark.parametrize("when", ["at once", "between files", "noticed"])
async def test_a_drive_that_disappears_never_leaves_a_model_underneath(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, when: str
) -> None:
    async with cluster(tmp_path) as both:
        owner = await both.owner()
        page = await owner.page()
        drive = owner._location(page.default_location_id or "").path  # pyright: ignore[reportPrivateUsage]
        moved = drive.with_name("unplugged")
        remote = cast(PeerModelStore, both.library.remote_store)
        real = remote.stage

        async def unplug(
            entry: StoreModelEntry, root: Path, progress: Progress
        ) -> Path:
            def gone() -> None:
                # What is under a mount point shows once its drive is gone.
                if not moved.exists():
                    _ = drive.rename(moved)
                    drive.mkdir(mode=0o700)

            async def after(done: int, total: int) -> None:
                gone()
                await progress(done, total)

            if when == "between files":
                return await real(entry, root, after)
            gone()
            if when == "noticed":
                await asyncio.sleep(3)
            return await real(entry, root, progress)

        monkeypatch.setattr(remote, "stage", unplug)
        model = page.models[0]
        saved = await both.run(
            "preserve",
            "save",
            model_id=model.model_id,
            generation_id=model.generation_id,
        )
        assert saved.state == "failed", saved
        assert saved.error_code == "archive_unavailable"
        assert not any(drive.iterdir())
        assert not (moved / ".incoming").exists()


@pytest.mark.asyncio
async def test_cleanup_never_deletes_from_a_drive_mounted_since(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with cluster(tmp_path) as both:
        owner = await both.owner()
        page = await owner.page()
        drive = owner._location(page.default_location_id or "").path  # pyright: ignore[reportPrivateUsage]
        moved = drive.with_name("unplugged")
        real = PreservationHost._finish  # pyright: ignore[reportPrivateUsage]
        theirs: list[Path] = []

        def replace(
            host: PreservationHost,
            job_id: str,
            state: Literal["failed", "cancelled", "interrupted"],
            code: str,
        ) -> None:
            if not moved.exists():
                _ = drive.rename(moved)
                theirs.append(drive / ".incoming" / job_id / "theirs")
                theirs[0].parent.mkdir(parents=True)
                _ = theirs[0].write_text("not ours")
            real(host, job_id, state, code)

        def fails(_request: Path) -> tuple[str, ...]:
            return (sys.executable, "-c", "raise SystemExit(1)")

        monkeypatch.setattr(PreservationHost, "_finish", replace)
        monkeypatch.setattr(preservation_host, "preservation_worker_command", fails)
        model = page.models[0]
        _ = await both.run(
            "preserve",
            "save",
            model_id=model.model_id,
            generation_id=model.generation_id,
        )
        for _ in range(100):
            if not (moved / ".incoming").exists():
                break
            await asyncio.sleep(0.05)
        assert theirs[0].read_text() == "not ours"
        assert not (moved / ".incoming").exists()


@pytest.mark.asyncio
async def test_a_missing_folder_is_never_recreated_for_a_download(
    tmp_path: Path,
) -> None:
    async def fetch(_file: PreparedFile, _offset: int) -> AsyncGenerator[bytes]:
        yield b"block"

    file = PreparedFile(path="weights/model.bin", size_bytes=5)
    with pytest.raises(FileNotFoundError):
        await fetch_prepared(tmp_path / "gone" / file.path, file, fetch)
    assert not (tmp_path / "gone").exists()


def test_index_copies_appear_complete_and_outlive_their_readers(
    tmp_path: Path,
) -> None:
    def view(free: int, digest: str) -> StoreView:
        entry = StoreModelEntry(
            model_id=f"example/{digest}",
            store_path=f"example--{digest}",
            files=[],
            downloaded_at="2026-12-23T00:00:00Z",
            total_bytes=1,
        )
        return remote_view(
            tmp_path / "views",
            StoreSnapshot(entries=(entry,), deletions={}, free_bytes=free),
        )

    def again(free: int) -> StoreView:
        return view(free, "a")

    with ThreadPoolExecutor(8) as threads:
        same = list(threads.map(again, range(16)))
    assert len({item.root for item in same}) == 1
    first = same[0].root
    others = [view(0, name).root for name in ("b", "c", "d")]
    # Work that began with the first index can still read it.
    assert all((root / "registry.json").is_file() for root in (first, *others))
    os.utime(first, (0, 0))
    _ = view(0, "d")
    assert not first.exists() and others[0].is_dir()
