"""Search for models before the cluster has a Sovereign Library.

Someone may browse Find first and choose where the Library lives only when they
keep a model. Until then the computer they are using holds their source choices
and search caches in a small folder of its own. It cannot save anything. Once a
Library is created its computer copies those files, and this folder is deleted.
"""

from __future__ import annotations

import asyncio
import re
import shutil
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path, PurePosixPath
from typing import Final, final
from uuid import uuid4

from loguru import logger
from pydantic import Field, JsonValue

from skulk.store.library_store import (
    Fetch,
    PreparedFile,
    fetch_prepared,
    prepared_files,
)
from skulk.store.preservation_contracts import PreservationContract
from skulk.store.preservation_journal import PreservationHostError, secure_directory
from skulk.store.sovereign_find import FindRequest, SovereignFind
from skulk.utils.fs import run_to_end

MAX_BROWSE_BYTES: Final = 256 * 1024 * 1024
MAX_BROWSE_FILES: Final = 8192

_SHARED = re.compile(
    r"(?:browse-sources-v1|hub-search|sovereign-swarm"
    r"|openface-(?:source|swarm|tracker)"
    r"|pirate-face-(?:search|swarm|tracker))\.json"
    r"|(?:registry|openface-cache|mirror-directory)/.+"
)
"""Source choices and public search caches. Never keys, jobs or accounts."""
_PRIVATE = re.compile(r"(?:.*/)?(?:\..*|.*\.(?:pem|key|lock))")


def shareable(path: str) -> bool:
    """Return whether a new Library may receive this file."""
    return _SHARED.fullmatch(path) is not None and _PRIVATE.fullmatch(path) is None


class BrowseHandoff(PreservationContract):
    """Access to the choices and caches a new Library should start with."""

    source_node_id: str = Field(
        min_length=1, max_length=256, description="Node the operator browsed on."
    )
    capability_token: str = Field(
        min_length=1, max_length=256, description="Access to exactly these files."
    )
    files: tuple[PreparedFile, ...] = Field(
        # The body arrives as parsed JSON, which has lists and no tuples.
        strict=False,
        max_length=MAX_BROWSE_FILES,
        description="Every file to copy.",
    )


@final
class LibraryBrowse:
    """One node's Find, for as long as the cluster has no Library."""

    def __init__(self, root: Path) -> None:
        """Create the service without creating its folder.

        Args:
            root: Folder used only while no Library exists.
        """
        self._root = root
        self._lock = asyncio.Lock()
        self._find: SovereignFind | None = None

    async def request(self, control: FindRequest) -> dict[str, JsonValue]:
        """Answer a search or source choice. Saving is refused.

        Raises:
            PreservationHostError: ``library_not_configured`` for a save.
        """
        if control.action in {"plan", "start"}:
            raise PreservationHostError("library_not_configured")
        async with self._lock:
            if self._find is None:
                await run_to_end(secure_directory, self._root)
                self._find = SovereignFind(self._root, _nowhere, asyncio.Lock())
            find = self._find
        return await find.request(control)

    @asynccontextmanager
    async def shared_files(self) -> AsyncIterator[dict[str, Path]]:
        """Yield stable copies of the choices and caches for a new Library."""
        copy = self._root / f"handoff-{uuid4().hex}"
        try:
            try:
                files = await run_to_end(self._copy, copy)
            except (OSError, ValueError) as error:
                # Losing them only means choosing sources again.
                logger.warning(f"Could not copy the earlier Find choices: {error}")
                files = {}
            yield files
        finally:
            await run_to_end(shutil.rmtree, copy, True)

    def _copy(self, target: Path) -> dict[str, Path]:
        home = self._root / "sovereign-find"
        if not home.is_dir():
            return {}
        total = 0
        for source in sorted(home.rglob("*")):
            name = source.relative_to(home).as_posix()
            if not shareable(name) or not source.is_file():
                continue
            # A link is copied as its content; the new Library restores it.
            if not source.resolve().is_relative_to(home.resolve()):
                continue
            total += source.stat().st_size
            if total > MAX_BROWSE_BYTES:
                raise ValueError("the search caches are too large to copy")
            destination = target / name
            destination.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            _ = shutil.copyfile(source, destination)
        files = prepared_files(target) if target.is_dir() else {}
        if len(files) > MAX_BROWSE_FILES:
            raise ValueError("the search caches have too many files to copy")
        return files

    async def discard(self) -> None:
        """Delete the folder once the cluster has a Library."""
        async with self._lock:
            await self._close()
            if self._root.is_dir():
                await run_to_end(shutil.rmtree, self._root, True)

    async def close(self) -> None:
        """Drain searches, keeping the folder for the next start."""
        async with self._lock:
            await self._close()

    async def _close(self) -> None:
        if self._find is not None:
            await self._find.close()
            self._find = None


def _nowhere() -> tuple[str, Path | None]:
    raise PreservationHostError("library_not_configured")


async def receive_browse(
    root: Path, files: tuple[PreparedFile, ...], fetch: Fetch
) -> bool:
    """Give a new Library the choices and caches the operator browsed with.

    Args:
        root: The new Library's private data folder.
        files: Files offered by the computer the operator used.
        fetch: Reads them.

    Returns:
        Whether they were copied. A Library that already has its own is
        never changed.

    Raises:
        OSError: A file could not be fetched or written.
        ValueError: The offer holds something a Library must not receive.
    """
    home = root / "sovereign-find"
    if not files or home.exists():
        return False
    if (
        not all(shareable(file.path) for file in files)
        or sum(file.size_bytes for file in files) > MAX_BROWSE_BYTES
    ):
        raise ValueError("unexpected files in a search handoff")
    staged = root / f".sovereign-find-{uuid4().hex}"
    try:
        await run_to_end(secure_directory, staged)
        for file in files:
            await fetch_prepared(staged / file.path, file, fetch)
        await run_to_end(_restore_links, staged)
        await run_to_end(staged.rename, home)
    finally:
        await run_to_end(shutil.rmtree, staged, True)
    return True


def _restore_links(home: Path) -> None:
    """Point each registry's current root back at its history file."""
    for current in home.rglob("root.json"):
        history = current.parent / "root_history"
        content = current.read_bytes()
        match = next(
            (
                item
                for item in sorted(history.glob("*"))
                if item.read_bytes() == content
            ),
            None,
        )
        if match is None:
            continue
        current.unlink()
        current.symlink_to(PurePosixPath("root_history", match.name))
