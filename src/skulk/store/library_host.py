"""Own the cluster's Sovereign Library on the computer the operator chose.

This computer need not host the Model Store. The service exists on every node
with an API, so any of them can list its drives and become the holder, but it
opens the private journal only where a Library was created.
"""

from __future__ import annotations

import asyncio
import secrets
import sqlite3
import sys
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import NamedTuple, final

from loguru import logger
from pydantic import Field

from skulk.shared.types.library_host import LibraryRecord, NodeLibrary
from skulk.store.library_browse import LibraryBrowse, receive_browse
from skulk.store.library_choice import LibraryChoice, LibraryResolution
from skulk.store.library_drives import LIBRARY_FOLDER, DriveList, LibraryDrive
from skulk.store.library_store import (
    Fetch,
    PreparedFile,
    RemoteModelStore,
)
from skulk.store.model_store import ModelStore
from skulk.store.preservation_contracts import (
    FolderConfirmation,
    FolderReviewRequest,
    PreservationContract,
)
from skulk.store.preservation_folders import FolderObservation, observe_folder
from skulk.store.preservation_host import PreservationHost
from skulk.store.preservation_journal import PreservationHostError
from skulk.utils.fs import run_to_end

REVIEW_LIMIT = 16


class LibraryReview(PreservationContract):
    """What Create Library would do, shown before anything is written."""

    review_id: str = Field(
        pattern=r"^[0-9a-f]{64}$", description="Exact reviewed location to create."
    )
    install_id: str = Field(description="Computer the review belongs to.")
    computer: str = Field(description="That computer's name.")
    drive: str = Field(description="Name of the chosen drive or folder.")
    folder: str = Field(description="Name of the folder Sovereign would use.")
    free_bytes: int = Field(ge=0, description="Space available there now.")
    creates_folder: bool = Field(description="Whether the folder will be created.")
    expires_at: int = Field(ge=0, description="Review expiry in Unix seconds.")


class _Reviewed(NamedTuple):
    request: FolderReviewRequest
    observation: FolderObservation


@final
class LibraryHost:
    """One node's Library: its drives, its claim, and its private owner."""

    def __init__(
        self,
        root: Path,
        choice: LibraryChoice,
        store: Callable[[], ModelStore | None],
        *,
        drives: DriveList | None = None,
        can_hold: bool | None = None,
    ) -> None:
        """Create the service without opening or creating any private data.

        Args:
            root: Private data folder of this node's Library.
            choice: Durable record of the cluster's choice.
            store: Returns the Model Store this node hosts now, if any.
            drives: Drive reader, replaceable for tests.
            can_hold: Override for tests; Windows cannot hold a Library.
        """
        self.root = root
        self.choice = choice
        self.can_hold = sys.platform != "win32" if can_hold is None else can_hold
        self.remote_store: RemoteModelStore | None = None
        """Reaches a Model Store on another computer. Set before first use."""
        self.browse = LibraryBrowse(root.with_name("library-browse"))
        """Find on this node while the cluster has no Library."""
        self._store = store
        self._drives = drives or DriveList()
        self._lock = asyncio.Lock()
        self._owner: PreservationHost | None = None
        self._reviews: dict[str, _Reviewed] = {}
        self._stopped = False

    def advert(self) -> NodeLibrary:
        """Return this node's reading for the rest of the cluster."""
        memory = self.choice.memory
        return NodeLibrary(
            owned=memory.owned, known=memory.known, can_hold=self.can_hold
        )

    def adopt_existing(self, name: str) -> LibraryRecord | None:
        """Keep an earlier version's Library where it is, on its first start.

        Earlier versions kept the Library on the Model Store's computer without
        recording that. Only that computer adopts, and only a Library that was
        actually used, so leftovers elsewhere never compete with it.

        Args:
            name: This computer's display name.

        Returns:
            The new record, or ``None`` when there is nothing to adopt.
        """
        memory = self.choice.memory
        if (
            memory.owned is not None
            or memory.known is not None
            or not self.can_hold
            or self._store() is None
            or not library_was_used(self.root)
        ):
            return None
        record = self.choice.claim(name, 0)
        logger.info("Kept the existing Sovereign Library on this computer")
        return record

    async def owner(self) -> PreservationHost:
        """Open this node's Library, which must be the cluster's current one."""
        async with self._lock:
            return self._open()

    def _open(self) -> PreservationHost:
        if self._stopped:
            raise PreservationHostError("preservation_host_stopped")
        if not self.can_hold:
            raise PreservationHostError("library_host_unsupported")
        if self._owner is None:
            self._owner = PreservationHost(
                self._store, self.root, remote_store=self.remote_store
            )
        return self._owner

    async def drives(self) -> tuple[LibraryDrive, ...]:
        """List drives by name and free space, without their paths."""
        if not self.can_hold:
            return ()
        return tuple(item.drive for item in await self._drives.read())

    async def review(
        self, computer: str, *, drive_id: str | None = None, path: str | None = None
    ) -> LibraryReview:
        """Check one location without creating a folder, key or journal.

        Args:
            computer: This computer's display name.
            drive_id: Drive from :meth:`drives`.
            path: Folder picked in this computer's own folder window.

        Returns:
            An expiring review that only this node can turn into a Library.
        """
        if not self.can_hold:
            raise PreservationHostError("library_host_unsupported")
        if (drive_id is None) == (path is None):
            raise PreservationHostError("invalid_storage_selection")
        if path is not None:
            selected = Path(path)
            # Picking a folder that already holds copies means that folder, even
            # when an earlier version gave it another name.
            if (
                selected.name != LIBRARY_FOLDER
                and await self._enrolled(selected) is None
            ):
                selected = selected / LIBRARY_FOLDER
            label = (selected.parent.name or "Drive")[:80]
        else:
            located = next(
                (
                    item
                    for item in await self._drives.read()
                    if item.drive.drive_id == drive_id
                ),
                None,
            )
            if located is None:
                raise PreservationHostError("library_drive_unavailable")
            if not located.drive.can_hold:
                raise PreservationHostError("library_drive_unsupported")
            selected, label = located.folder, located.drive.name
        request = FolderReviewRequest(path=str(selected), label=label)
        store = self._store()
        forbidden = (self.root,) if store is None else (self.root, store.store_path)
        async with self._lock:
            enrolled = await self._enrolled(selected)
            observation = await asyncio.to_thread(
                observe_folder, request, forbidden=forbidden, enrolled_id=enrolled
            )
            now = int(time.time())
            self._reviews = {
                key: item
                for key, item in self._reviews.items()
                if item.observation.view.expires_at > now
            }
            while len(self._reviews) >= REVIEW_LIMIT:
                self._reviews.pop(next(iter(self._reviews)))
            review_id = secrets.token_hex(32)
            self._reviews[review_id] = _Reviewed(request, observation)
        view = observation.view
        return LibraryReview(
            review_id=review_id,
            install_id=self.choice.install_id,
            computer=computer,
            drive=label,
            folder=selected.name,
            free_bytes=view.free_bytes,
            creates_folder=view.creates_folder,
            expires_at=view.expires_at,
        )

    async def _enrolled(self, selected: Path) -> str | None:
        """Recognize a folder this Library already uses, so it can be reselected."""
        if not (self.root / "journal.sqlite3").is_file():
            return None
        owner = self._open()
        path = await asyncio.to_thread(
            lambda: selected.parent.resolve(strict=True) / selected.name
        )
        return owner.enrolled_location(path)

    async def create(
        self,
        review_id: str,
        name: str,
        resolution: LibraryResolution,
        browsed: tuple[tuple[PreparedFile, ...], Fetch] | None = None,
    ) -> LibraryRecord:
        """Create the reviewed folder, then record this node's claim.

        The claim is written last, so an interrupted creation leaves the
        cluster's previous choice in force.

        Args:
            review_id: Review issued by this node.
            name: This computer's display name.
            resolution: The cluster's state the operator acted on.
            browsed: Source choices and search caches from the computer the
                operator browsed on. Losing them only means choosing sources
                again, so a failed copy never stops the Library.

        Returns:
            The claim now in force. Adding a drive to the Library this node
            already holds keeps the existing claim.
        """
        async with self._lock:
            # Another choice may have finished while this one waited. The claim
            # below checks again, for one learned during the folder setup.
            if self.choice.newest() > resolution.revision:
                raise PreservationHostError("library_host_changed")
            reviewed = self._reviews.pop(review_id, None)
            if reviewed is None or reviewed.observation.view.expires_at <= int(
                time.time()
            ):
                raise PreservationHostError("storage_review_expired")
            owner = self._open()
            current = await owner.review_folder(reviewed.request)
            if not reviewed.observation.same_place(owner.reviewed_folder()):
                raise PreservationHostError("storage_review_changed")
            await owner.setup_folder(
                FolderConfirmation(review_id=current.review_id, confirmed=True)
            )
            if (
                resolution.held_by(self.choice.install_id)
                and resolution.record is not None
            ):
                return resolution.record
            if browsed is not None:
                try:
                    _ = await receive_browse(self.root, *browsed)
                except (OSError, ValueError) as error:
                    logger.warning(f"Could not keep the earlier Find choices: {error}")
            return await run_to_end(self.choice.claim, name, resolution.revision)

    async def follow(self, adverts: Mapping[str, NodeLibrary]) -> LibraryResolution:
        """Learn a newer choice, and stop work this node can no longer control.

        Another computer may hold the Library now, or two may claim it. Either
        way every control refuses, Cancel included, so no job or sharing may
        keep running here.
        """
        resolution = await asyncio.to_thread(self.choice.remember, adverts)
        if resolution.record is not None:
            await self.browse.discard()
        if self._owner is not None and self._lost(resolution):
            async with self._lock:
                # This computer may have been chosen again while this waited.
                resolution = self.choice.resolve(adverts)
                if self._lost(resolution):
                    await self._close()
        return resolution

    def _lost(self, resolution: LibraryResolution) -> bool:
        """Whether this node may no longer control a Library it has open."""
        return resolution.state == "conflict" or (
            resolution.record is not None
            and resolution.record.install_id != self.choice.install_id
        )

    async def resume(self) -> None:
        """Resume sharing the operator approved earlier, only on the holder.

        Reads and lazy construction never resume sharing. This explicit start
        checks the mirror's private intent and unexpired grant again.
        """
        memory = self.choice.memory
        marker = self.root / "managed-mirror" / "mirror.json"
        if (
            memory.owned is None
            or memory.known is None
            or memory.owned.library_id != memory.known.library_id
            or not await asyncio.to_thread(marker.is_file)
        ):
            return
        try:
            await (await self.owner()).mirrors.resume_at_startup()
        except (ValueError, OSError) as error:
            code = (
                error.code
                if isinstance(error, PreservationHostError)
                else "mirror_resume_unavailable"
            )
            logger.warning("Persistent preservation mirror did not resume: {}", code)

    async def stop(self) -> None:
        """Drain this node's Library work. A failed close can be retried."""
        self._stopped = True
        try:
            await self.browse.close()
        finally:
            async with self._lock:
                await self._close()

    async def _close(self) -> None:
        # Kept until its close succeeds, so a failed close can be retried.
        if self._owner is not None:
            await self._owner.close()
            self._owner = None


def library_was_used(root: Path) -> bool:
    """Return whether a data folder holds a Library someone actually set up."""
    copies = root / "sovereign-find" / "copies"
    if copies.is_dir() and next(copies.iterdir(), None) is not None:
        return True
    journal = root / "journal.sqlite3"
    if not journal.is_file():
        return False
    try:
        connection = sqlite3.connect(f"{journal.absolute().as_uri()}?mode=ro", uri=True)
        try:
            return (
                connection.execute(
                    "SELECT 1 FROM settings WHERE key LIKE 'location:%' "
                    "UNION ALL SELECT 1 FROM copies LIMIT 1"
                ).fetchone()
                is not None
            )
        finally:
            connection.close()
    except sqlite3.Error as error:
        # Unreadable is not empty. Keeping the claim shows the real problem.
        logger.warning(f"Could not inspect the existing Sovereign Library: {error}")
        return True
