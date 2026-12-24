"""Agree on the one computer that holds the cluster's Sovereign Library.

The Library's computer keeps the record beside its data and announces it. Every
other node remembers the newest record it has seen. Nothing here depends on the
Model Store or on the shared cluster settings, which an out-of-date node could
overwrite when it rejoins.
"""

from __future__ import annotations

import json
import os
import secrets
import threading
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Literal, final

from loguru import logger
from pydantic import Field, ValidationError

from skulk.shared.types.library_host import (
    MAX_LIBRARY_REVISION,
    LibraryRecord,
    NodeLibrary,
)
from skulk.store.preservation_journal import PreservationHostError
from skulk.utils.pydantic_ext import FrozenModel
from skulk.utils.runtime_files import sync_directory

LibraryState = Literal["unconfigured", "ready", "unreachable", "conflict"]


class LibraryMemory(FrozenModel):
    """The one small record a node keeps on disk about the Library."""

    schema_version: Literal[1] = 1
    owned: LibraryRecord | None = Field(
        default=None, description="The Library whose data is on this node."
    )
    known: LibraryRecord | None = Field(
        default=None, description="The newest choice this node has seen."
    )


class LibraryResolution(FrozenModel):
    """The cluster's current answer, from this node's point of view."""

    state: LibraryState
    record: LibraryRecord | None = Field(
        default=None, description="Current choice, absent when unset or in conflict."
    )
    revision: int = Field(
        default=0, ge=0, description="Newest revision seen, for stale-change refusal."
    )
    unused: tuple[LibraryRecord, ...] = Field(
        default=(), description="Libraries that exist but are not the current choice."
    )

    def held_by(self, install_id: str) -> bool:
        """Return whether this installation is the current, available holder."""
        return (
            self.state == "ready"
            and self.record is not None
            and self.record.install_id == install_id
        )


def resolve_library(
    adverts: Mapping[str, NodeLibrary], memory: LibraryMemory, install_id: str
) -> LibraryResolution:
    """Choose the current Library from live readings and this node's memory.

    Args:
        adverts: Readings of nodes that are connected now, by installation ID.
        memory: What this node holds and remembers.
        install_id: This node's own installation ID.

    Returns:
        The newest choice. It is ``ready`` only when the computer that made it
        is connected and still holds that same Library.
    """
    held = {
        advert.owned.library_id: advert.owned
        for holder, advert in adverts.items()
        if holder != install_id
        and advert.owned is not None
        and advert.owned.install_id == holder
    }
    if memory.owned is not None:
        held[memory.owned.library_id] = memory.owned
    seen = [
        *held.values(),
        *(advert.known for advert in adverts.values() if advert.known is not None),
        *([memory.known] if memory.known is not None else []),
    ]
    if not seen:
        return LibraryResolution(state="unconfigured")
    revision = max(record.revision for record in seen)
    current = {
        record.library_id: record for record in seen if record.revision == revision
    }
    if len(current) > 1:
        return LibraryResolution(
            state="conflict", revision=revision, unused=_ordered(held.values())
        )
    ((library_id, record),) = current.items()
    live = held.get(library_id)
    return LibraryResolution(
        state="ready" if live is not None else "unreachable",
        # A holder's reading can be older than what this node remembers of the
        # same Library. Keeping the older one would let a replaced Library win.
        record=record,
        revision=revision,
        unused=_ordered(item for key, item in held.items() if key != library_id),
    )


def _ordered(records: Iterable[LibraryRecord]) -> tuple[LibraryRecord, ...]:
    return tuple(sorted(records, key=lambda item: (item.name, item.library_id)))


@final
class LibraryChoice:
    """Durable memory of the Library's computer on this node."""

    def __init__(self, path: Path, install_id: str) -> None:
        """Load the record, treating an unreadable one as nothing remembered.

        Args:
            path: Private JSON file in this node's data home.
            install_id: This node's stable installation ID.
        """
        self._path = path
        self._mutex = threading.Lock()
        self.install_id = install_id
        self.memory = self._read()

    def _read(self) -> LibraryMemory:
        try:
            memory = LibraryMemory.model_validate_json(self._path.read_bytes())
        except FileNotFoundError:
            return LibraryMemory()
        except (OSError, ValidationError) as error:
            # The Library's own data is untouched. Its computer can be chosen
            # again, which finds the same files.
            logger.error(f"Sovereign Library record could not be read: {error}")
            return LibraryMemory()
        if memory.owned is not None and memory.owned.install_id != self.install_id:
            # A copied data folder must not make two computers claim one Library.
            logger.warning("Ignoring a Sovereign Library record from another computer")
            return LibraryMemory(known=memory.known)
        return memory

    def _write(self, memory: LibraryMemory) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        partial = self._path.with_name(self._path.name + "." + secrets.token_hex(8))
        descriptor = os.open(partial, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        try:
            with os.fdopen(descriptor, "wb") as stream:
                stream.write(json.dumps(memory.model_dump(mode="json")).encode())
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(partial, self._path)
            # Without this a power cut could bring the previous choice back.
            sync_directory(self._path.parent)
        except BaseException:
            partial.unlink(missing_ok=True)
            raise
        self.memory = memory

    def resolve(self, adverts: Mapping[str, NodeLibrary]) -> LibraryResolution:
        """Resolve the current Library against connected nodes' readings."""
        return resolve_library(adverts, self.memory, self.install_id)

    def remember(self, adverts: Mapping[str, NodeLibrary]) -> LibraryResolution:
        """Resolve, and keep a newer settled choice so it survives a restart.

        A conflict is never remembered: each side keeps its own choice until
        the operator settles it.
        """
        with self._mutex:
            resolution = self.resolve(adverts)
            if resolution.record is not None and resolution.record != self.memory.known:
                self._write(self.memory.model_copy(update={"known": resolution.record}))
            return resolution

    def newest(self) -> int:
        """Return the newest revision this node holds or remembers."""
        return max(
            (
                record.revision
                for record in (self.memory.owned, self.memory.known)
                if record is not None
            ),
            default=0,
        )

    def claim(self, name: str, revision: int) -> LibraryRecord:
        """Record that this node now holds the cluster's Library.

        Args:
            name: This computer's display name.
            revision: Revision the operator acted on; the claim follows it.

        Returns:
            The durable record. Reclaiming keeps this node's Library identity.

        Raises:
            PreservationHostError: A newer choice was made since.
        """
        with self._mutex:
            if self.newest() > revision or revision >= MAX_LIBRARY_REVISION:
                raise PreservationHostError("library_host_changed")
            record = LibraryRecord(
                library_id=self.memory.owned.library_id
                if self.memory.owned is not None
                else secrets.token_hex(16),
                install_id=self.install_id,
                name=name[:255],
                revision=revision + 1,
            )
            self._write(LibraryMemory(owned=record, known=record))
            return record
