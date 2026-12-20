"""Account-private, short-lived requests from an explicitly linked desktop Library."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Literal, final

from foxlight_model_preservation.local_host.library import Library
from foxlight_model_preservation.local_host.owner import Journal
from foxlight_model_preservation.local_host.skulk_link import Selection
from foxlight_model_preservation.models import Digest, Record
from foxlight_model_preservation.signing import (
    canonical_bytes,
    encode_record,
    strict_json,
)
from pydantic import Field, JsonValue

from skulk.store.sovereign_library import LibraryCopy, LibraryModel
from skulk.store.sovereign_session import Connection, LibrarySession, Progress
from skulk.utils.runtime_files import (
    RuntimeLock,
    is_private_directory,
    read_private,
    write_private,
)


class _Request(Record):
    version: Literal["sovereign.local.v1"]
    request_id: Digest
    sent_at: int
    generation: Digest | None
    message: dict[str, JsonValue]


class _Grant(Record):
    connection: Connection
    generation: Digest
    home: str = Field(min_length=1, max_length=4096)
    owner: Digest


class _Owner(Record):
    owner_id: Digest


def _locate(grant: _Grant, identity: Selection) -> LibraryCopy | None:
    home = Path(grant.home)
    if (
        not home.is_absolute()
        or not is_private_directory(home)
        or _Owner.model_validate_json(
            read_private(home / "library-owner.json")
        ).owner_id
        != grant.owner
    ):
        return None
    journal = Journal.model_validate_json(
        read_private(home / "journal.json", 8 * 1024 * 1024)
    )
    for copy in journal.copies:
        if (
            copy.copy_id == identity.copy_id
            and copy.manifest_id == identity.manifest_id
        ):
            return LibraryCopy(
                Library(home).find("copies/" + copy.copy_id), copy.trust, identity, home
            )
    return None


@final
class DesktopConnection:
    """Serve the local account only, with no URL, port or browser-supplied paths.

    The OS account is the trust boundary. A grant must bind this installation,
    cluster and Library generation. The separate startup protocol has no access.
    """

    def __init__(
        self,
        root: Path,
        connection: Connection,
        *,
        place: Callable[[LibraryModel, str], Awaitable[Progress]],
        observe: Callable[[str], Awaitable[Progress]],
        eligible: Callable[[LibraryModel], bool],
    ) -> None:
        self._root = root
        self._connection = connection
        self._current: _Grant | None = None
        self._session: LibrarySession | None = None
        self._last = ""
        self._place = place
        self._observe = observe
        self._eligible = eligible

    def _grant(self) -> _Grant | None:
        try:
            if is_private_directory(self._root):
                grant = _Grant.model_validate_json(
                    read_private(self._root / "library-access.json", 32768)
                )
                if grant.connection == self._connection:
                    return grant
        except (OSError, ValueError):
            pass
        return None

    def library_access(self) -> tuple[Path, str] | None:
        """Resolve a still-approved Library for this installation and cluster."""
        grant = self._grant()
        if not grant:
            return None
        home = Path(grant.home)
        if (
            not home.is_absolute()
            or not is_private_directory(home)
            or _Owner.model_validate_json(
                read_private(home / "library-owner.json")
            ).owner_id
            != grant.owner
        ):
            raise ValueError("library_unavailable")
        return home, grant.generation

    def authorized(self) -> bool:
        """Recheck the exact grant immediately before submitting a placement."""
        current = self._current
        if current is None or current != self._grant():
            return False
        try:
            return self.library_access() == (Path(current.home), current.generation)
        except (OSError, ValueError):
            return False

    def _read(self) -> _Request | None:
        if not is_private_directory(self._root):
            return None
        request = _Request.model_validate_json(
            read_private(self._root / "request.json", 8192)
        )
        if request.request_id == self._last or abs(time.time() - request.sent_at) > 6:
            return None
        return request

    def _respond(self, request: _Request, message: JsonValue) -> None:
        if not is_private_directory(self._root):
            return
        current = _Request.model_validate_json(
            read_private(self._root / "request.json", 8192)
        )
        if current != request:
            return
        write_private(
            self._root / "response.json",
            canonical_bytes(
                {
                    "version": "sovereign.local.v1",
                    "request_id": request.request_id,
                    "connection": strict_json(encode_record(self._connection)),
                    "message": message,
                }
            ),
        )

    async def poll(self) -> None:
        """Claim a fresh request once. Stale, malformed and foreign grants fail closed."""
        if not (self._root / "request.json").exists():
            return
        if not is_private_directory(self._root):
            return
        lock = RuntimeLock(self._root, "attachment.lock")
        try:
            request = await asyncio.to_thread(self._read)
            if request is None:
                return
            grant = await asyncio.to_thread(self._grant)
            if grant is None or grant.generation != request.generation:
                if request.message == {
                    "version": "sovereign.skulk.v1",
                    "action": "hello",
                }:
                    self._last = request.request_id
                    await asyncio.to_thread(
                        self._respond,
                        request,
                        {"version": "sovereign.skulk.v1", "state": "running"},
                    )
                return
            self._last = request.request_id
            if self._current != grant or self._session is None:
                if self._session is not None:
                    self._session.revoke()
                self._current = grant
                self._session = LibrarySession(
                    self._connection,
                    grant=lambda: self._connection if self._grant() == grant else None,
                    locate=lambda identity: _locate(grant, identity),
                    eligible=self._eligible,
                    place=self._place,
                    observe=self._observe,
                )
            result = await self._session.exchange(canonical_bytes(request.message))
            if await asyncio.to_thread(self._grant) == grant:
                await asyncio.to_thread(self._respond, request, strict_json(result))
        except FileNotFoundError:
            # The desktop consumed the reply or closed while we were polling.
            return
        finally:
            lock.close()
