"""Owning-API storage for finished video containers and their thumbnails.

The worker that rendered a clip streams it here over the ``OUTPUT_MEDIA``
plane in bounded raw chunks. The store assembles each artifact into a staging
file, verifies size and digest against what the producer declared, and only
then commits it under the job's directory. Committed artifacts expire after a
bounded lifetime, the store holds at most a configured number of bytes, and a
new artifact evicts the oldest committed ones when it would not otherwise fit
or when the disk is nearly full, so an API node's disk is never an unbounded
archive.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import time
from collections.abc import Collection
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO, Literal, Protocol

from pydantic import BaseModel, ConfigDict

from skulk.shared.types.common import CommandId
from skulk.utils.runtime_files import create_file, private_directory

VideoArtifactPurpose = Literal["video", "thumbnail", "music"]

_ARTIFACT_FILENAMES: dict[VideoArtifactPurpose, str] = {
    "video": "output.mp4",
    "thumbnail": "thumbnail.jpg",
    "music": "output.wav",
}
_MAX_ARTIFACT_BYTES = 4 * 1024 * 1024 * 1024
"""Absolute ceiling on one artifact, well above any 15 s 768p container."""
_MAX_STASHED_CHUNKS = 256
"""Out-of-order chunks held per assembly on a reordering transport."""
_MAX_STASHED_BYTES = 64 * 1024 * 1024
"""Bytes of early chunks held per assembly before the transfer is refused."""
DEFAULT_MAX_STORE_BYTES = 32 * 1024 * 1024 * 1024
"""Default ceiling on committed plus in-flight artifact bytes per API node."""
_DISK_RESERVE_BYTES = 1024 * 1024 * 1024
"""Free space the store leaves on its filesystem for everything else."""


class StoredVideoArtifact(BaseModel):
    """One committed artifact on the owning API's disk."""

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")

    command_id: CommandId
    purpose: VideoArtifactPurpose
    file_path: Path
    content_type: str
    size_bytes: int
    sha256: str
    expires_at: float
    verified: bool = True
    """Whether the bytes on disk were hashed by this process. Adopted
    artifacts start unverified and are hashed on first access."""


class _Digest(Protocol):
    """The slice of a hashlib object the assembler relies on."""

    def update(self, data: bytes, /) -> None: ...

    def hexdigest(self) -> str: ...


@dataclass(eq=False)
class _Assembly:
    """One artifact being received chunk by chunk."""

    purpose: VideoArtifactPurpose
    content_type: str
    total_bytes: int
    total_chunks: int
    staging_path: Path
    handle: IO[bytes]
    digest: _Digest = field(default_factory=hashlib.sha256)
    received_bytes: int = 0
    next_sequence: int = 1
    stash: dict[int, bytes] = field(default_factory=dict)
    """Chunks that arrived ahead of ``next_sequence`` on a reordering transport."""
    stashed_bytes: int = 0


def _file_sha256(path: Path) -> str | None:
    """Hash one file; ``None`` when it cannot be read."""

    digest = hashlib.sha256()
    try:
        with path.open("rb") as handle:
            while chunk := handle.read(1024 * 1024):
                digest.update(chunk)
    except OSError:
        return None
    return digest.hexdigest()


class VideoStore:
    """Disk-backed, expiring store for generated video artifacts."""

    def __init__(
        self,
        storage_dir: Path,
        default_expiry_seconds: int = 24 * 3600,
        *,
        max_total_bytes: int = DEFAULT_MAX_STORE_BYTES,
        private_custody: bool = False,
    ) -> None:
        self._storage_dir = storage_dir
        self._default_expiry_seconds = default_expiry_seconds
        self._max_total_bytes = max_total_bytes
        self._private_custody = private_custody
        self._artifacts: dict[tuple[CommandId, VideoArtifactPurpose], StoredVideoArtifact] = {}
        self._assemblies: dict[tuple[CommandId, VideoArtifactPurpose], _Assembly] = {}
        if private_custody:
            private_directory(self._storage_dir)
        else:
            self._storage_dir.mkdir(parents=True, exist_ok=True)

    @property
    def storage_dir(self) -> Path:
        """Root directory holding one subdirectory per job."""
        return self._storage_dir

    def reserved_bytes(self) -> int:
        """Bytes committed on disk plus bytes declared by open assemblies."""

        return sum(stored.size_bytes for stored in self._artifacts.values()) + sum(
            assembly.total_bytes for assembly in self._assemblies.values()
        )

    def _free_disk_bytes(self) -> int | None:
        try:
            return shutil.disk_usage(self._storage_dir).free
        except OSError:
            # An unmeasurable filesystem is not a reason to refuse; the write
            # itself fails loudly if the disk is really full.
            return None

    def disk_headroom_bytes(self) -> int | None:
        """Measure free filesystem bytes after the shared safety reserve.

        In-flight promises are not deducted here. Owners composing several
        stores must subtract every store's unwritten bytes from this headroom.
        A negative value means the reserve is already consumed; ``None`` keeps
        the existing unmeasurable-filesystem policy, with write errors surfaced.
        """
        free = self._free_disk_bytes()
        return None if free is None else free - _DISK_RESERVE_BYTES

    def unwritten_bytes(self) -> int:
        """Return output promised but not written, including reordered chunks."""
        return self._unwritten_assembly_bytes()

    def _unwritten_assembly_bytes(self) -> int:
        """Bytes open assemblies have declared but not yet written to disk."""

        return sum(
            max(0, assembly.total_bytes - assembly.received_bytes)
            for assembly in self._assemblies.values()
        )

    def _fits(self, total_bytes: int, *, released: int = 0) -> bool:
        """Whether an artifact fits once ``released`` bytes have been evicted."""

        if self.reserved_bytes() - released + total_bytes > self._max_total_bytes:
            return False
        headroom = self.disk_headroom_bytes()
        if headroom is None:
            return True
        # Free space still counts the unwritten remainder of every open
        # assembly, which is already promised to those transfers.
        promised = self.unwritten_bytes() + total_bytes
        return headroom + released >= promised

    def _evictable(self, exclude: CommandId, keep: Collection[CommandId]) -> dict[CommandId, float]:
        """Jobs eviction may take, each with its earliest expiry."""

        assembling = {command_id for command_id, _purpose in self._assemblies}
        expiry: dict[CommandId, float] = {}
        for (command_id, _purpose), stored in self._artifacts.items():
            if command_id == exclude or command_id in assembling or command_id in keep:
                continue
            expiry[command_id] = min(expiry.get(command_id, stored.expires_at), stored.expires_at)
        return expiry

    def _job_bytes(self, command_id: CommandId) -> int:
        return sum(
            stored.size_bytes
            for (owner, _purpose), stored in self._artifacts.items()
            if owner == command_id
        )

    def _make_room(
        self, command_id: CommandId, total_bytes: int, keep: Collection[CommandId]
    ) -> tuple[CommandId, ...]:
        """Evict whole jobs, oldest expiry first, until the artifact fits.

        Eviction never touches the job the artifact belongs to, a job still
        receiving an artifact, or a job in ``keep`` (the caller's live jobs
        whose other half is still in flight). The decision is made before
        anything is deleted: if the artifact cannot fit even with every
        evictable job gone, ``ValueError`` is raised and nothing is evicted.
        """

        if self._fits(total_bytes):
            return ()
        candidates = self._evictable(command_id, keep)
        evictable_bytes = sum(self._job_bytes(victim) for victim in candidates)
        if not self._fits(total_bytes, released=evictable_bytes):
            raise ValueError("the video store has no room for this artifact")
        evicted: list[CommandId] = []
        for victim in sorted(candidates, key=candidates.__getitem__):
            # Each deletion is already reflected in the reserved total and
            # in the filesystem's free space, so the check is plain again.
            if self._fits(total_bytes):
                break
            self.delete(victim)
            evicted.append(victim)
        return tuple(evicted)

    def open_assembly(
        self,
        command_id: CommandId,
        purpose: VideoArtifactPurpose,
        *,
        content_type: str,
        total_bytes: int,
        total_chunks: int,
        keep: Collection[CommandId] = (),
    ) -> tuple[CommandId, ...]:
        """Begin receiving one artifact; replaces any half-received attempt.

        ``keep`` names jobs eviction must not touch (the caller's live jobs).
        Returns the ids of jobs whose artifacts were evicted to make room, so
        the caller can mark those jobs expired.
        """

        if total_bytes <= 0 or total_bytes > _MAX_ARTIFACT_BYTES:
            raise ValueError("artifact size is outside the accepted range")
        if purpose == "music" and (total_bytes > 64 * 1024 * 1024 or content_type != "audio/wav"):
            raise ValueError("music output must be audio/wav and at most 64 MiB")
        self.abort_assembly(command_id, purpose)
        evicted = self._make_room(command_id, total_bytes, keep)
        directory = self._storage_dir / str(command_id)
        staging_path = directory / f"{_ARTIFACT_FILENAMES[purpose]}.part"
        if self._private_custody:
            private_directory(directory)
            staging_path.unlink(missing_ok=True)
            handle: IO[bytes] = os.fdopen(create_file(staging_path, 0o600), "wb")
        else:
            directory.mkdir(parents=True, exist_ok=True)
            handle = staging_path.open("wb")
        self._assemblies[(command_id, purpose)] = _Assembly(
            purpose=purpose,
            content_type=content_type,
            total_bytes=total_bytes,
            total_chunks=total_chunks,
            staging_path=staging_path,
            handle=handle,
        )
        return evicted

    def append(
        self,
        command_id: CommandId,
        purpose: VideoArtifactPurpose,
        sequence: int,
        data: bytes,
    ) -> None:
        """Append one in-order chunk to an open assembly."""

        assembly = self._assemblies.get((command_id, purpose))
        if assembly is None:
            raise ValueError("no open assembly for this artifact")
        if sequence < assembly.next_sequence or sequence in assembly.stash:
            return  # duplicate re-delivery
        if sequence > assembly.total_chunks:
            raise ValueError(f"artifact chunk {sequence} exceeds the declared count")
        if sequence != assembly.next_sequence:
            # Zenoh delivers a stream in order; the gossipsub fallback may not.
            # Hold a bounded window of early chunks and drain them in order.
            if (
                len(assembly.stash) >= _MAX_STASHED_CHUNKS
                or assembly.stashed_bytes + len(data) > _MAX_STASHED_BYTES
            ):
                raise ValueError(
                    f"artifact reorder window exceeded waiting for chunk "
                    f"{assembly.next_sequence}"
                )
            assembly.stash[sequence] = data
            assembly.stashed_bytes += len(data)
            return
        self._write_chunk(assembly, data)
        while assembly.next_sequence in assembly.stash:
            early = assembly.stash.pop(assembly.next_sequence)
            assembly.stashed_bytes -= len(early)
            self._write_chunk(assembly, early)

    @staticmethod
    def _write_chunk(assembly: _Assembly, data: bytes) -> None:
        if assembly.received_bytes + len(data) > assembly.total_bytes:
            raise ValueError("artifact chunks exceed the declared size")
        assembly.handle.write(data)
        assembly.digest.update(data)
        assembly.received_bytes += len(data)
        assembly.next_sequence += 1

    def commit(
        self,
        command_id: CommandId,
        purpose: VideoArtifactPurpose,
        *,
        sha256: str,
        total_chunks: int,
    ) -> StoredVideoArtifact:
        """Verify and publish an assembled artifact."""

        assembly = self._assemblies.pop((command_id, purpose), None)
        if assembly is None:
            raise ValueError("no open assembly for this artifact")
        assembly.handle.close()
        try:
            if assembly.stash:
                raise ValueError("artifact completed with chunks still missing")
            if assembly.next_sequence - 1 != total_chunks or total_chunks != assembly.total_chunks:
                raise ValueError("artifact chunk count does not match its declaration")
            if assembly.received_bytes != assembly.total_bytes:
                raise ValueError("artifact byte count does not match its declaration")
            if assembly.digest.hexdigest() != sha256:
                raise ValueError("artifact failed SHA-256 verification")
        except ValueError:
            assembly.staging_path.unlink(missing_ok=True)
            raise
        final_path = assembly.staging_path.with_suffix("")
        assembly.staging_path.replace(final_path)
        stored = StoredVideoArtifact(
            command_id=command_id,
            purpose=purpose,
            file_path=final_path,
            content_type=assembly.content_type,
            size_bytes=assembly.received_bytes,
            sha256=sha256,
            expires_at=time.time() + self._default_expiry_seconds,
        )
        self._artifacts[(command_id, purpose)] = stored
        return stored

    def adopt(
        self,
        command_id: CommandId,
        purpose: VideoArtifactPurpose,
        *,
        content_type: str,
        size_bytes: int,
        sha256: str,
        expires_at: float,
    ) -> bool:
        """Re-attach an artifact committed by a previous process.

        The job registry is the durable record of what was verified; the file
        is registered when it exists with the recorded size and is hashed
        against the recorded digest on first access before it is served.
        Returns whether the artifact is now registered.
        """

        path = self._storage_dir / str(command_id) / _ARTIFACT_FILENAMES[purpose]
        try:
            if not path.is_file() or path.stat().st_size != size_bytes:
                return False
        except OSError:
            return False
        if time.time() > expires_at:
            return False
        self._artifacts[(command_id, purpose)] = StoredVideoArtifact(
            command_id=command_id,
            purpose=purpose,
            file_path=path,
            content_type=content_type,
            size_bytes=size_bytes,
            sha256=sha256,
            expires_at=expires_at,
            verified=False,
        )
        return True

    def purge_unknown(self, keep: set[CommandId]) -> int:
        """Delete job directories that no served or in-flight job owns."""

        removed = 0
        try:
            entries = list(self._storage_dir.iterdir())
        except OSError:
            return 0
        for entry in entries:
            if not entry.is_dir():
                continue
            command_id = CommandId(entry.name)
            if command_id in keep or any(
                key[0] == command_id for key in (*self._artifacts, *self._assemblies)
            ):
                continue
            shutil.rmtree(entry, ignore_errors=True)
            removed += 1
        return removed

    def abort_assembly(self, command_id: CommandId, purpose: VideoArtifactPurpose) -> None:
        """Discard a partial artifact."""

        assembly = self._assemblies.pop((command_id, purpose), None)
        if assembly is None:
            return
        assembly.handle.close()
        assembly.staging_path.unlink(missing_ok=True)

    def has_open_assembly(self, command_id: CommandId, purpose: VideoArtifactPurpose) -> bool:
        """Whether an artifact is currently being received."""
        return (command_id, purpose) in self._assemblies

    def assembly_complete(self, command_id: CommandId, purpose: VideoArtifactPurpose) -> bool:
        """Whether an open assembly has received every declared chunk in order."""

        assembly = self._assemblies.get((command_id, purpose))
        return (
            assembly is not None
            and not assembly.stash
            and assembly.next_sequence - 1 == assembly.total_chunks
        )

    def get(
        self, command_id: CommandId, purpose: VideoArtifactPurpose = "video"
    ) -> StoredVideoArtifact | None:
        """Return a committed artifact unless it has expired."""

        stored = self._artifacts.get((command_id, purpose))
        if stored is None:
            return None
        if time.time() > stored.expires_at:
            self.delete(command_id)
            return None
        if not stored.verified:
            # A previous process verified these bytes; anything could have
            # touched the file since. Hash once before serving it as verified.
            if _file_sha256(stored.file_path) != stored.sha256:
                self.delete(command_id)
                return None
            stored = stored.model_copy(update={"verified": True})
            self._artifacts[(command_id, purpose)] = stored
        return stored

    def delete(self, command_id: CommandId) -> None:
        """Remove every artifact and partial assembly for one job."""

        for purpose in _ARTIFACT_FILENAMES:
            self.abort_assembly(command_id, purpose)
            self._artifacts.pop((command_id, purpose), None)
        shutil.rmtree(self._storage_dir / str(command_id), ignore_errors=True)

    def cleanup_expired(self) -> int:
        """Delete expired jobs; returns how many were removed."""

        now = time.time()
        expired = {
            command_id
            for (command_id, _purpose), stored in self._artifacts.items()
            if now > stored.expires_at
        }
        for command_id in expired:
            self.delete(command_id)
        return len(expired)
