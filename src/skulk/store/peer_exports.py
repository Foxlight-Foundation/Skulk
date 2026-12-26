"""Short-lived capabilities for exporting node-local staged artifacts."""

from __future__ import annotations

import secrets
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Final, final

from skulk.store.installed_cards import (
    InstalledCardRecord,
    read_installed_card_with_fallback,
    verify_installed_card,
)

type FileSnapshot = tuple[int, int, int, int]

RETRANSMISSION_BYTES: Final = 64 * 1024 * 1024
"""Lost bytes a small transfer may send again, on top of its own size."""


@dataclass(frozen=True)
class ArtifactExportGrant:
    """One random, bounded and target-bound artifact export capability."""

    token: str
    files: Mapping[str, tuple[Path, int]]
    target_node_id: str
    byte_ceiling: int
    expires_at: float
    record: InstalledCardRecord | None = None
    authorized: Callable[[], bool] | None = None
    """Rechecked before every read, so a withdrawn permission stops a transfer."""


@dataclass(frozen=True)
class AuthorizedArtifactRead:
    """One validated byte interval within an export capability."""

    path: Path
    grant: ArtifactExportGrant
    start_offset: int
    end_offset: int

    @property
    def byte_count(self) -> int:
        """Number of file bytes selected by this read."""

        return self.end_offset - self.start_offset + 1


@final
class ArtifactExportManager:
    """Issue and validate process-local artifact export capabilities."""

    def __init__(self, lifetime_seconds: float = 900.0) -> None:
        self._lifetime_seconds = lifetime_seconds
        self._grants: dict[str, ArtifactExportGrant] = {}
        self._remaining_bytes: dict[str, int] = {}
        self._file_snapshots: dict[str, dict[str, FileSnapshot]] = {}

    def issue(
        self,
        model_directory: Path,
        *,
        manifest_sha256: str,
        target_node_id: str,
    ) -> ArtifactExportGrant:
        """Issue a random capability for one exact complete manifest."""

        record = read_installed_card_with_fallback(model_directory)
        if (
            record is None
            or record.manifest_sha256 != manifest_sha256
            or not verify_installed_card(model_directory, record)
        ):
            raise ValueError("artifact manifest is unavailable or changed")
        root = model_directory.resolve()
        files: dict[str, tuple[Path, int]] = {}
        for entry in record.files:
            candidate = (root / entry.path).resolve()
            if not candidate.is_relative_to(root):
                raise ValueError("artifact manifest is unavailable or changed")
            files[entry.path] = (candidate, entry.size_bytes)
        return self._grant(files, target_node_id, record=record)

    def issue_files(
        self,
        files: Mapping[str, tuple[Path, int]],
        *,
        target_node_id: str,
        authorized: Callable[[], bool],
        lifetime_seconds: float,
    ) -> ArtifactExportGrant:
        """Issue a capability for exact files that do not share one directory.

        The capability may be used to send each byte about twice, so a transfer
        can continue after dropped connections.

        Args:
            files: Artifact-relative path to the file that holds its bytes and
                the exact size to serve.
            target_node_id: Node allowed to redeem the capability.
            authorized: Rechecked before every read.
            lifetime_seconds: How long the capability lasts.

        Raises:
            ValueError: When a file is missing or has another size.
        """
        for path, size in files.values():
            if not path.is_file() or path.stat().st_size != size:
                raise ValueError("artifact file is unavailable or changed")
        return self._grant(
            files,
            target_node_id,
            authorized=authorized,
            lifetime_seconds=lifetime_seconds,
            # Bytes are charged when sent, and a dropped connection loses some
            # that then have to be sent again.
            byte_ceiling=2 * sum(size for _, size in files.values())
            + RETRANSMISSION_BYTES,
        )

    def _grant(
        self,
        files: Mapping[str, tuple[Path, int]],
        target_node_id: str,
        *,
        record: InstalledCardRecord | None = None,
        authorized: Callable[[], bool] | None = None,
        lifetime_seconds: float | None = None,
        byte_ceiling: int | None = None,
    ) -> ArtifactExportGrant:
        now = time.time()
        self._discard_expired(now)
        token = secrets.token_urlsafe(32)
        grant = ArtifactExportGrant(
            token=token,
            files=files,
            target_node_id=target_node_id,
            byte_ceiling=sum(size for _, size in files.values())
            if byte_ceiling is None
            else byte_ceiling,
            expires_at=now + (lifetime_seconds or self._lifetime_seconds),
            record=record,
            authorized=authorized,
        )
        self._grants[token] = grant
        self._remaining_bytes[token] = grant.byte_ceiling
        self._file_snapshots[token] = {
            name: _file_snapshot(path) for name, (path, _) in files.items()
        }
        return grant

    def resolve(
        self,
        token: str,
        *,
        target_node_id: str,
        relative_path: str,
        range_header: str | None = None,
    ) -> AuthorizedArtifactRead:
        """Authorize one bounded read without crossing the artifact boundary.

        Args:
            token: Random capability token returned by :meth:`issue`.
            target_node_id: Store node identity bound into the grant.
            relative_path: Manifest-relative file requested by the store.
            range_header: Optional single HTTP ``bytes`` range for resumption.

        Returns:
            The authorized path, grant, and inclusive byte interval. Call
            :meth:`consume` as chunks are actually emitted.
        """

        now = time.time()
        self._discard_expired(now)
        grant = self._grants.get(token)
        if grant is None or grant.target_node_id != target_node_id:
            raise PermissionError("invalid artifact export capability")
        if grant.authorized is not None and not grant.authorized():
            raise PermissionError("artifact export permission was withdrawn")
        selected = grant.files.get(relative_path)
        if selected is None:
            raise PermissionError("file is outside the granted manifest")
        candidate, size = selected
        if candidate.is_symlink() or not candidate.is_file():
            raise FileNotFoundError(relative_path)
        issued_snapshot = self._file_snapshots.get(token, {}).get(relative_path)
        if issued_snapshot is None or _file_snapshot(candidate) != issued_snapshot:
            raise PermissionError("granted artifact file changed")
        start_offset, end_offset = _range_bounds(
            size,
            range_header,
        )
        remaining = self._remaining_bytes.get(token, 0)
        response_bytes = end_offset - start_offset + 1
        if response_bytes > remaining:
            raise PermissionError("artifact export byte ceiling exhausted")
        return AuthorizedArtifactRead(
            path=candidate,
            grant=grant,
            start_offset=start_offset,
            end_offset=end_offset,
        )

    def consume(self, token: str, delivered_bytes: int) -> None:
        """Charge bytes actually emitted by one authorized response chunk."""

        if delivered_bytes <= 0:
            raise ValueError("delivered_bytes must be positive")
        now = time.time()
        self._discard_expired(now)
        if token not in self._grants:
            raise PermissionError("invalid artifact export capability")
        remaining = self._remaining_bytes.get(token, 0)
        if delivered_bytes > remaining:
            raise PermissionError("artifact export byte ceiling exhausted")
        self._remaining_bytes[token] = remaining - delivered_bytes

    def _discard_expired(self, now: float) -> None:
        for token, grant in tuple(self._grants.items()):
            if grant.expires_at <= now:
                # Grants are issued and resolved on threads, which may both do this.
                self._grants.pop(token, None)
                self._remaining_bytes.pop(token, None)
                self._file_snapshots.pop(token, None)


def _file_snapshot(path: Path) -> FileSnapshot:
    """Capture stable local-file identity for one short-lived capability."""

    stat = path.stat()
    return (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns)


def _range_bounds(file_size: int, range_header: str | None) -> tuple[int, int]:
    """Return inclusive HTTP range bounds, rejecting ambiguous requests."""

    if range_header is None:
        return (0, file_size - 1)
    if not range_header.startswith("bytes=") or "," in range_header:
        raise PermissionError("unsupported artifact export range")
    bounds = range_header.removeprefix("bytes=").split("-", 1)
    if len(bounds) != 2 or not bounds[0].isdigit():
        raise PermissionError("unsupported artifact export range")
    start = int(bounds[0])
    end_text = bounds[1]
    end = int(end_text) if end_text.isdigit() else file_size - 1
    if start >= file_size or end < start or end >= file_size:
        raise PermissionError("artifact export range is outside the granted file")
    return (start, end)
