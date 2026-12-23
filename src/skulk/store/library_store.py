"""Let a Library save from and restore to a Model Store on another computer.

The Library reads the store's index to list and check installed models. Saving
stages the exact files beside the Library's own copies. Restoring prepares the
model beside the copies too, then the store's computer fetches, checks and
publishes it, so the Model Store keeps exactly one writer.
"""

from __future__ import annotations

import asyncio
import hashlib
import os
import shutil
import threading
import time
from collections.abc import AsyncGenerator, Awaitable, Callable, Mapping
from contextlib import aclosing
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Final, Protocol, final
from uuid import uuid4

import anyio
from foxlight_model_preservation.models import TrustProfile, canonical_path
from pydantic import BaseModel, ConfigDict, Field, field_validator

from skulk.store.installed_cards import read_installed_card, write_installed_card
from skulk.store.model_store import (
    ModelStore,
    StoreModelEntry,
    StoreReconciliationTombstones,
    StoreRegistryIndex,
)
from skulk.store.preservation import flush_tree
from skulk.store.preservation_journal import PreservationHostError, secure_directory
from skulk.store.preservation_live import (
    publish_recovered_home,
    validate_existing_recovery,
    validate_prepared_home,
)
from skulk.utils.fs import make_folders_below

RESTORE_RESERVE_BYTES: Final = 32 * 1024 * 1024
FETCH_ATTEMPTS: Final = 5
FETCH_RETRY_SECONDS: Final = 2.0
MAX_RESTORE_FILES: Final = 20_000
VIEW_SECONDS: Final = 600
"""How long an index copy stays after its last use."""
_VIEWS = threading.Lock()

Progress = Callable[[int, int], Awaitable[None]]
"""Receives completed and total bytes."""

Identity = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]


class _Wire(BaseModel):
    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")


class StoreSnapshot(_Wire):
    """What a Library elsewhere needs to know about the Model Store."""

    entries: tuple[StoreModelEntry, ...] = Field(
        description="Every installed model, with its complete installed record."
    )
    deletions: dict[str, str] = Field(
        description="Names an operator deleted, which a restore must confirm."
    )
    free_bytes: int = Field(ge=0, description="Space available in the Model Store.")


class PreparedFile(_Wire):
    """One file of a model prepared on the Library's computer."""

    path: str = Field(min_length=1, max_length=4096)
    size_bytes: int = Field(ge=0)

    @field_validator("path")
    @classmethod
    def validate_path(cls, value: str) -> str:
        """Refuse absolute, ambiguous and escaping paths."""
        return canonical_path(value)


class StoreRestoreRequest(_Wire):
    """Ask the Model Store's computer to fetch and publish a prepared model."""

    job_id: Identity = Field(description="The Library's restore job.")
    source_node_id: str = Field(description="Node that prepared the model.")
    capability_token: str = Field(
        min_length=1, max_length=256, description="Access to the prepared files."
    )
    files: tuple[PreparedFile, ...] = Field(
        min_length=1, max_length=MAX_RESTORE_FILES, description="Every prepared file."
    )
    manifest_id: Identity = Field(description="Exact copy being restored.")
    trust: TrustProfile = Field(description="Keys the Library trusts for the copy.")
    historical: bool = Field(description="Whether an expired proof was accepted.")
    deletions: dict[str, str] = Field(description="Deletions the operator confirmed.")
    existing_companions: dict[str, str] = Field(
        description="Reviewed companions already installed, by entry digest."
    )


class StoreRestoreProgress(_Wire):
    """One line of a restore's progress, ending with ``done`` or an error."""

    received_bytes: int = Field(default=0, ge=0, description="Bytes fetched so far.")
    done: bool = Field(default=False, description="The model is in the Model Store.")
    error_code: str | None = Field(
        default=None, max_length=128, description="Why the restore stopped."
    )


@dataclass(frozen=True)
class RestoreHandoff:
    """A prepared model and the decisions that apply to it."""

    job_id: str
    home: Path
    manifest_id: str
    trust: TrustProfile
    historical: bool
    deletions: dict[str, str]
    existing_companions: dict[str, str]


class RemoteModelStore(Protocol):
    """The cluster's Model Store, hosted by another computer."""

    async def snapshot(self, *, fresh: bool = True) -> StoreSnapshot:
        """Return its index, or refuse with ``model_store_unreachable``.

        Args:
            fresh: ``False`` accepts a reading a few seconds old, for a page
                that polls. Decisions always read the store again.
        """
        ...

    async def stage(
        self, entry: StoreModelEntry, root: Path, progress: Progress
    ) -> Path:
        """Copy one installed model into a private folder and return its path."""
        ...

    async def restore(self, handoff: RestoreHandoff, progress: Progress) -> None:
        """Publish a prepared model there and wait for the outcome."""
        ...


@final
@dataclass(frozen=True)
class StoreView:
    """The Model Store's index, whether it is local or on another computer.

    ``root`` is the store itself, or a private folder with only the remote
    store's index and installed records. Either answers which files a model
    needs; only a local store also has their bytes there.
    """

    root: Path
    entries: tuple[StoreModelEntry, ...]
    deletions: dict[str, str]
    free_bytes: int

    def entry(self, model_id: str) -> StoreModelEntry | None:
        """Return one installed model's entry."""
        return next((item for item in self.entries if item.model_id == model_id), None)

    def path(self, model_id: str) -> Path | None:
        """Return the folder with one model's installed record."""
        entry = self.entry(model_id)
        path = None if entry is None else self.root / canonical_path(entry.store_path)
        return path.absolute() if path is not None and path.is_dir() else None


def local_view(store: ModelStore) -> StoreView:
    """Read the Model Store this computer hosts."""
    tombstones = store.store_path / ".skulk" / "reconciliation-tombstones.json"
    return StoreView(
        store.store_path,
        tuple(store.list_models()),
        StoreReconciliationTombstones.model_validate_json(
            tombstones.read_bytes()
        ).deleted_aliases
        if tombstones.exists()
        else {},
        _free_bytes(store.store_path),
    )


def _free_bytes(path: Path) -> int:
    """Return free space, or nothing for a store folder that is not there."""
    try:
        return shutil.disk_usage(path).free
    except FileNotFoundError:
        return 0


def store_snapshot(store: ModelStore) -> StoreSnapshot:
    """Describe this computer's Model Store to a Library elsewhere."""
    view = local_view(store)
    return StoreSnapshot(
        entries=view.entries, deletions=view.deletions, free_bytes=view.free_bytes
    )


def remote_view(parent: Path, snapshot: StoreSnapshot) -> StoreView:
    """Write a remote store's index and records where local planning can read them.

    Each distinct index gets its own folder, so work that is still reading an
    earlier one is never changed under it. A folder appears complete or not at
    all, and stays until nothing has asked for it for ten minutes.

    Args:
        parent: Private folder for these index copies.
        snapshot: The remote store's current index.
    """
    index = StoreRegistryIndex(
        entries={entry.model_id: entry for entry in snapshot.entries}
    ).model_dump_json()
    root = parent / hashlib.sha256(index.encode()).hexdigest()
    with _VIEWS:
        if not (root / "registry.json").is_file():
            shutil.rmtree(root, ignore_errors=True)
            building = parent / f".building-{uuid4().hex}"
            try:
                secure_directory(building)
                for entry in snapshot.entries:
                    if entry.installed_card is not None:
                        write_installed_card(
                            building / canonical_path(entry.store_path),
                            entry.installed_card,
                        )
                (building / "registry.json").write_text(index)
                building.rename(root)
            finally:
                shutil.rmtree(building, ignore_errors=True)
        os.utime(root)
        unused = time.time() - VIEW_SECONDS
        for item in parent.iterdir():
            if item != root and item.stat().st_mtime < unused:
                shutil.rmtree(item, ignore_errors=True)
    return StoreView(root, snapshot.entries, snapshot.deletions, snapshot.free_bytes)


def prepared_files(home: Path) -> dict[str, Path]:
    """List every regular file of a prepared model by its relative path."""
    return {
        path.relative_to(home).as_posix(): path
        for path in sorted(home.rglob("*"))
        if path.is_file() and not path.is_symlink()
    }


Fetch = Callable[[PreparedFile, int], AsyncGenerator[bytes]]
"""Streams one prepared file from a byte offset."""


def local_fetch(files: Mapping[str, Path]) -> Fetch:
    """Read prepared files that are already on this computer."""

    async def fetch(file: PreparedFile, offset: int) -> AsyncGenerator[bytes]:
        source = await run_to_end(files[file.path].open, "rb")
        try:
            _ = source.seek(offset)
            while chunk := await run_to_end(source.read, 1024 * 1024):
                yield chunk
        finally:
            await run_to_end(source.close)

    return fetch


@final
class StoreRestore:
    """Fetch one prepared model to this computer's Model Store and publish it."""

    def __init__(
        self, store: ModelStore, custom_cards: Path, request: StoreRestoreRequest
    ) -> None:
        """Create the restore without writing anything."""
        self.received_bytes = 0
        self.publishing = False
        """Set once the commit began. It must then finish, not be cancelled."""
        self._store = store
        self._custom_cards = custom_cards
        self._request = request

    async def run(self, fetch: Fetch) -> None:
        """Fetch, verify and publish, leaving nothing behind on failure.

        Args:
            fetch: Reads prepared files from the Library's computer.

        Raises:
            PreservationHostError: The store has no room or changed since review.
            OSError: A file could not be fetched or written.
            ValueError: The prepared model failed verification.
        """
        request, store = self._request, self._store
        total = sum(file.size_bytes for file in request.files)
        parent = store.store_path / ".library-restores"
        # One restore runs at a time, so anything here is from one that crashed.
        await run_to_end(shutil.rmtree, parent, True)
        usage = await run_to_end(shutil.disk_usage, store.store_path)
        if usage.free < total + RESTORE_RESERVE_BYTES:
            raise PreservationHostError("insufficient_space")
        home = parent / request.job_id
        try:
            await run_to_end(secure_directory, home)
            for file in request.files:
                await fetch_prepared(home / file.path, file, fetch, self._received)
            await run_to_end(flush_tree, home)
            await run_to_end(validate_prepared_home, home)
            async with store.preservation_lease():
                await run_to_end(
                    validate_existing_recovery,
                    home,
                    store.store_path,
                    tuple(request.existing_companions),
                )
                # Hashing existing companions can take minutes and may still be
                # cancelled. Only the commit itself must finish.
                self.publishing = True
                await publish_recovered_home(
                    store,
                    home,
                    request.job_id,
                    self._custom_cards,
                    manifest_id=request.manifest_id,
                    trust=request.trust,
                    mode="historical" if request.historical else "fresh",
                    deletions=request.deletions,
                    existing_companions=request.existing_companions,
                )
        finally:
            await run_to_end(shutil.rmtree, parent, True)

    def _received(self, count: int) -> None:
        self.received_bytes += count


async def fetch_prepared(
    target: Path,
    file: PreparedFile,
    fetch: Fetch,
    received: Callable[[int], None] | None = None,
) -> None:
    """Copy one prepared file, continuing after a dropped connection.

    Args:
        target: New file to write.
        file: Its reviewed name and size.
        fetch: Reads it from the computer that prepared it.
        received: Told how many bytes each block added.
    """
    root = target.parents[len(Path(file.path).parts) - 1]
    await run_to_end(make_folders_below, root, file.path)
    output = await run_to_end(target.open, "xb")
    try:
        failures = 0
        while (offset := output.tell()) < file.size_bytes:
            try:
                async with aclosing(fetch(file, offset)) as chunks:
                    async for chunk in chunks:
                        if output.tell() + len(chunk) > file.size_bytes:
                            raise ValueError("a prepared file grew while copying")
                        _ = await run_to_end(output.write, chunk)
                        if received is not None:
                            received(len(chunk))
                if output.tell() < file.size_bytes:
                    raise OSError("a prepared file ended early")
            except OSError:
                failures = 1 if output.tell() > offset else failures + 1
                if failures >= FETCH_ATTEMPTS:
                    raise
                await asyncio.sleep(FETCH_RETRY_SECONDS)
    finally:
        await run_to_end(output.close)


async def run_to_end[**P, T](
    work: Callable[P, T], *args: P.args, **kwargs: P.kwargs
) -> T:
    """Run file work on a thread and wait for its end, even when cancelled.

    A thread cannot be stopped. Closing its file, deleting its folder or letting
    the next restore begin while it still works would corrupt either one, and
    closing a file under a stalled drive would block the event loop.

    Args:
        work: Blocking file work.
        args: Its positional arguments.
        kwargs: Its keyword arguments.

    Returns:
        What ``work`` returned.
    """
    task = asyncio.create_task(asyncio.to_thread(work, *args, **kwargs))
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        with anyio.CancelScope(shield=True):
            _ = await asyncio.wait({task})
        if not task.cancelled():
            _ = task.exception()
        raise


def staged_record_matches(path: Path, entry: StoreModelEntry) -> bool:
    """Return whether a staged model still has the reviewed installed record."""
    return (
        entry.installed_card is not None
        and read_installed_card(path) == entry.installed_card
    )
