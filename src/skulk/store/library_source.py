"""Load an approved Sovereign Library copy without adding it to Model Store.

The Library stays the only durable copy. The machine that runs the model takes
an ordinary, evictable staged copy straight from it, whichever node either one
is on, the same way it stages a model from the store.

Trust comes from the approved model card. A base model's files must be exactly
the ones its card's bundle names, at the sizes and digests the card pins, so the
sending node cannot substitute them. A companion must be one the card declares,
from the repository, revision and file it pins. A card that pins no digests for
a companion leaves those to the sending node's signed Library record, the same
trust in a cluster member that staging a companion from the store has.
"""

from __future__ import annotations

import asyncio
import hashlib
import shutil
import threading
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import suppress
from pathlib import Path
from typing import Protocol

from foxlight_model_preservation.models import PreservationError
from foxlight_model_preservation.storage import directory
from loguru import logger
from pydantic import BaseModel, ConfigDict, Field

from skulk.shared.models.model_cards import ModelCard
from skulk.store.installed_cards import (
    LIBRARY_SOURCE_MARKER,
    InstalledArtifactRole,
    InstalledFileManifestEntry,
    build_file_manifest,
    build_installed_card_record,
    write_installed_card,
)

_TRANSFER_ATTEMPTS = 5
"""Consecutive attempts without a new byte before a transfer gives up."""


class LibraryArtifactOffer(BaseModel):
    """The exact files one Library copy provides for one artifact."""

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")

    artifact_model_id: str = Field(min_length=1, max_length=512)
    artifact_role: InstalledArtifactRole
    repository: str = Field(min_length=1, max_length=512)
    revision: str = Field(pattern=r"^[0-9a-f]{40}$")
    artifact_format: str = Field(min_length=1, max_length=64)
    artifact_file: str | None = Field(default=None, max_length=4096)
    files: tuple[InstalledFileManifestEntry, ...] = Field(
        min_length=1, max_length=10_000
    )

    @property
    def total_bytes(self) -> int:
        """Bytes this artifact occupies once staged."""
        return sum(entry.size_bytes for entry in self.files)


class LibraryTransferError(Exception):
    """The Library holds this copy, but its files could not be loaded."""


class LibraryTransfer(Protocol):
    """One authorized way to read an offered artifact."""

    offer: LibraryArtifactOffer
    archive: Path | None
    """The signed archive when the Library is on this machine."""

    def authorized(self) -> bool:
        """Whether the owner's permission still stands, when known locally."""
        ...

    def read(
        self, entry: InstalledFileManifestEntry, offset: int
    ) -> AsyncIterator[bytes]:
        """Stream one file from ``offset``. Raises ``OSError`` when interrupted."""
        ...

    async def renew(self) -> None:
        """Obtain fresh access to the same offer after an interruption."""
        ...


LibrarySource = Callable[[str, ModelCard], Awaitable[LibraryTransfer | None]]
"""Find an approved copy of an artifact (by alias) for the card that owns it."""


def _check_offer(offer: LibraryArtifactOffer, card: ModelCard) -> None:
    """Refuse an artifact or file list other than the one the approved card names."""
    paths = [entry.path for entry in offer.files]
    if len(set(paths)) != len(paths):
        raise LibraryTransferError("the Library offered a file twice")
    selected = card if offer.artifact_role == "base" else _companion(offer, card)
    if (
        selected is None
        or offer.artifact_model_id != str(selected.model_id)
        or offer.repository != str(selected.artifact_repository)
        or offer.revision != selected.source_revision
        or offer.artifact_file != selected.gguf_file
        or (selected.gguf_file is not None and selected.gguf_file not in paths)
    ):
        raise LibraryTransferError("the Library offered a different model")
    bundle = selected.artifact_bundle
    if bundle is None:
        if offer.artifact_role == "base":
            raise LibraryTransferError("the Library offered a different model")
        return
    offered = {entry.path: entry for entry in offer.files}
    if set(offered) != {item.path for item in bundle.files}:
        raise LibraryTransferError("the Library offered different files")
    for item in bundle.files:
        entry = offered[item.path]
        object_id = item.object_id or ""
        if entry.size_bytes != item.size_bytes or not (
            object_id == "sha256:" + entry.sha256 or object_id.startswith("git-sha1:")
        ):
            raise LibraryTransferError("the Library offered different files")


def _companion(offer: LibraryArtifactOffer, card: ModelCard) -> ModelCard | None:
    """Return the card's own selection for the offered companion, if it has one."""
    from skulk.store.preservation_closure import companion_selections

    return next(
        (
            selection
            for role, selection in companion_selections(card)
            if role == offer.artifact_role
            and str(selection.model_id) == offer.artifact_model_id
        ),
        None,
    )


def _copy_local(
    transfer: LibraryTransfer, folder: Path, authorized: Callable[[], bool]
) -> None:
    """Clone from an archive on this machine, copying only where cloning fails."""
    from skulk.store.sovereign_library import stage_bundle

    assert transfer.archive is not None
    with directory(transfer.archive) as source, directory(folder) as target:
        stage_bundle(
            source,
            target,
            folder,
            {
                entry.path: (entry.size_bytes, entry.sha256)
                for entry in transfer.offer.files
            },
            authorized,
        )


async def _owned[**P](
    canceled: threading.Event,
    write: Callable[P, None],
    *args: P.args,
    **kwargs: P.kwargs,
) -> None:
    """Run a file write in a thread and, when canceled, wait for it to stop.

    Otherwise a second attempt could share the folder with the first one's
    abandoned writer.
    """
    task = asyncio.ensure_future(asyncio.to_thread(write, *args, **kwargs))
    try:
        await asyncio.shield(task)
    except asyncio.CancelledError:
        canceled.set()
        while not task.done():
            with suppress(asyncio.CancelledError):
                await asyncio.wait({task})
        if not task.cancelled():
            task.exception()
        raise


def _start_clean(folder: Path) -> None:
    """Empty the staging folder: a local copy cannot resume part of a file."""
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)


def _append(path: Path, chunk: bytes) -> None:
    """Write off the event loop: a slow disk must not stall other requests."""
    with path.open("ab") as output:
        output.write(chunk)


async def _receive(
    transfer: LibraryTransfer,
    folder: Path,
    canceled: threading.Event,
    on_progress: Callable[[int, int], Awaitable[None]],
) -> None:
    """Stream every file, resuming an interrupted one where it stopped."""
    total = transfer.offer.total_bytes
    done = 0
    for entry in transfer.offer.files:
        destination = folder / entry.path
        if destination.is_file() and destination.stat().st_size == entry.size_bytes:
            done += entry.size_bytes
            await on_progress(done, total)
            continue
        await asyncio.to_thread(destination.parent.mkdir, parents=True, exist_ok=True)
        partial = destination.with_name(destination.name + ".partial")
        failures = 0
        while True:
            offset = partial.stat().st_size if partial.is_file() else 0
            if offset > entry.size_bytes:
                partial.unlink()
                offset = 0
            if offset == entry.size_bytes and partial.is_file():
                break
            received = 0
            try:
                await asyncio.to_thread(partial.touch)
                async for chunk in transfer.read(entry, offset):
                    received += len(chunk)
                    if offset + received > entry.size_bytes:
                        raise LibraryTransferError(
                            f"{entry.path} is larger than offered"
                        )
                    await _owned(canceled, _append, partial, chunk)
                    await on_progress(done + offset + received, total)
                if offset + received != entry.size_bytes:
                    raise OSError("the connection ended early")
            except OSError as error:
                failures = 1 if received else failures + 1
                if failures >= _TRANSFER_ATTEMPTS:
                    raise LibraryTransferError(
                        "the computer holding this Library copy stopped answering"
                    ) from error
                logger.warning(
                    f"Library transfer of {transfer.offer.artifact_model_id} "
                    f"interrupted at {entry.path}: {error}; resuming"
                )
                await asyncio.sleep(min(3 * failures, 15))
                with suppress(OSError):
                    await transfer.renew()
        await asyncio.to_thread(partial.replace, destination)
        done += entry.size_bytes


def _finish(
    offer: LibraryArtifactOffer,
    card: ModelCard,
    folder: Path,
    publish: Path,
    canceled: threading.Event,
    authorized: Callable[[], bool],
) -> None:
    """Hash what arrived, record exactly what it is, and publish it at once."""
    from skulk.download.download_utils import write_source_revision_marker
    from skulk.store.model_store_client import publish_staged_generation
    from skulk.store.sovereign_library import check_git_blobs

    manifest = build_file_manifest(folder, canceled.is_set)
    if {item.path: (item.size_bytes, item.sha256) for item in manifest} != {
        entry.path: (entry.size_bytes, entry.sha256) for entry in offer.files
    }:
        # Nothing here can be resumed: a later attempt must fetch fresh bytes.
        shutil.rmtree(folder, ignore_errors=True)
        raise LibraryTransferError("the Library copy's files do not match its record")
    base = offer.artifact_role == "base"
    if base:
        check_git_blobs(folder, card)
    write_source_revision_marker(folder, offer.revision)
    record = build_installed_card_record(
        folder,
        card,
        artifact_role=offer.artifact_role,
        artifact_model_id=offer.artifact_model_id,
        owner_model_id=None if base else str(card.model_id),
        owner_card_id=None if base else card.registry_card_id,
        artifact_repository=offer.repository,
        artifact_revision=offer.revision,
        artifact_format=offer.artifact_format,
        artifact_file=offer.artifact_file,
        file_manifest=manifest,
    )
    write_installed_card(folder, record)
    (folder / LIBRARY_SOURCE_MARKER).touch()
    # A start canceled this late must not put back a model that was since deleted
    # or staged again.
    if canceled.is_set():
        raise LibraryTransferError("loading from the Library was canceled")
    # Hashing a large model takes minutes, in which the owner may have withdrawn
    # permission. Another node's Library checked it until the last byte was sent.
    if not authorized():
        shutil.rmtree(folder, ignore_errors=True)
        raise LibraryTransferError("permission to use this Library copy has ended")
    publish_staged_generation(folder, publish)


async def stage_library_artifact(
    transfer: LibraryTransfer,
    card: ModelCard,
    *,
    staging_root: Path,
    destination: Path,
    capacity_preflight: Callable[[int], Awaitable[None]],
    on_progress: Callable[[int, int], Awaitable[None]],
) -> Path:
    """Stage one Library artifact as an ordinary evictable cache entry.

    Args:
        transfer: Authorized access to the offered files.
        card: The approved card, or the owning card for a companion.
        staging_root: This node's staging cache.
        destination: Final directory for the staged artifact.
        capacity_preflight: Makes room for the bytes still to be written.
        on_progress: Receives staged and total bytes.

    Returns:
        ``destination``, complete and carrying its installed-card record.

    Raises:
        LibraryTransferError: When the copy is offered but cannot be loaded.
            Callers must not fall back to downloading the model instead.
    """
    offer = transfer.offer
    try:
        _check_offer(offer, card)
    except PreservationError as error:
        raise LibraryTransferError(str(error)) from error
    key = hashlib.sha256(offer.model_dump_json().encode()).hexdigest()[:16]
    folder = (
        staging_root
        / ".skulk"
        / "replacement-generations"
        / f"{destination.name}-library-{key}"
    )
    canceled = threading.Event()

    def authorized() -> bool:
        return not canceled.is_set() and transfer.authorized()

    try:
        if transfer.archive is not None:
            await _owned(canceled, _start_clean, folder)
            await capacity_preflight(0)
            try:
                await _owned(canceled, _copy_local, transfer, folder, authorized)
            except PreservationError as error:
                if str(error) != "insufficient_space":
                    raise
                # Cloning takes no space. Only evict other models for a real copy.
                await _owned(canceled, _start_clean, folder)
                await capacity_preflight(offer.total_bytes)
                await _owned(canceled, _copy_local, transfer, folder, authorized)
            await on_progress(offer.total_bytes, offer.total_bytes)
        else:
            await asyncio.to_thread(folder.mkdir, parents=True, exist_ok=True)
            present = await asyncio.to_thread(
                lambda: sum(p.stat().st_size for p in folder.rglob("*") if p.is_file())
            )
            await capacity_preflight(max(0, offer.total_bytes - present))
            await _receive(transfer, folder, canceled, on_progress)
        await _owned(
            canceled, _finish, offer, card, folder, destination, canceled, authorized
        )
    except (OSError, ValueError) as error:
        raise LibraryTransferError(str(error) or type(error).__name__) from error
    except asyncio.CancelledError:
        canceled.set()
        raise
    return destination
