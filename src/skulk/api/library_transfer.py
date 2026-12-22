"""Read an approved Sovereign Library copy from this machine or a cluster peer."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Iterable
from pathlib import Path
from typing import Final, final
from urllib.parse import quote

import httpx
from loguru import logger

from skulk.api.sovereign import LibraryExport
from skulk.api.types import LibraryExportRequest, LibraryExportResponse
from skulk.store.installed_cards import InstalledFileManifestEntry
from skulk.store.library_source import LibraryArtifactOffer

LIBRARY_EXPORT_SECONDS: Final = 6 * 3600.0
"""Lifetime of one capability. An expired one is renewed, so this only bounds use."""

_ASK_TIMEOUT: Final = httpx.Timeout(connect=3.0, read=30.0, write=10.0, pool=5.0)
_READ_TIMEOUT: Final = httpx.Timeout(connect=5.0, read=60.0, write=10.0, pool=5.0)


@final
class LocalLibraryTransfer:
    """The Library is on this machine, so its archive is read directly."""

    def __init__(self, export: LibraryExport) -> None:
        self.offer: LibraryArtifactOffer = export.offer
        self.archive: Path | None = export.archive
        self._export = export

    def authorized(self) -> bool:
        """Recheck the owner's permission and receipt."""
        return self._export.authorized()

    async def read(
        self, entry: InstalledFileManifestEntry, offset: int
    ) -> AsyncIterator[bytes]:
        """Unused: a local archive is cloned or copied without a stream."""
        raise OSError("a local Library copy is not streamed")
        yield b""  # pragma: no cover - makes this an async generator

    async def renew(self) -> None:
        """Nothing expires locally."""


@final
class PeerLibraryTransfer:
    """The Library is on another node, which streams the files it offered."""

    def __init__(
        self,
        base_url: str,
        request: LibraryExportRequest,
        response: LibraryExportResponse,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.offer: LibraryArtifactOffer = response.offer
        self.archive: Path | None = None
        self._base_url = base_url
        self._request = request
        self._token = response.capability_token
        self._transport = transport

    def authorized(self) -> bool:
        """The node that holds the Library rechecks permission on every read."""
        return True

    async def read(
        self, entry: InstalledFileManifestEntry, offset: int
    ) -> AsyncIterator[bytes]:
        """Stream one offered file from ``offset``."""
        headers = {
            "X-Skulk-Store-Node": self._request.target_node_id,
            "Accept-Encoding": "identity",
        }
        if offset:
            headers["Range"] = f"bytes={offset}-"
        url = (
            f"{self._base_url}/store/internal/exports/{self._token}/"
            f"{quote(entry.path, safe='/')}"
        )
        try:
            async with (
                httpx.AsyncClient(
                    timeout=_READ_TIMEOUT, trust_env=False, transport=self._transport
                ) as client,
                client.stream("GET", url, headers=headers) as response,
            ):
                if response.status_code != (206 if offset else 200):
                    raise OSError(f"the Library answered HTTP {response.status_code}")
                async for chunk in response.aiter_bytes(1024 * 1024):
                    yield chunk
        except httpx.HTTPError as error:
            raise OSError(str(error) or type(error).__name__) from error

    async def renew(self) -> None:
        """Ask the same node again. A changed offer is refused."""
        response = await _ask(self._base_url, self._request, self._transport)
        if response is None or response.offer != self.offer:
            raise OSError("the Library no longer offers this copy")
        self._token = response.capability_token


async def _ask(
    base_url: str,
    request: LibraryExportRequest,
    transport: httpx.AsyncBaseTransport | None = None,
) -> LibraryExportResponse | None:
    """Ask one node. Any refusal or failure means it has no usable copy."""
    try:
        async with httpx.AsyncClient(
            timeout=_ASK_TIMEOUT, trust_env=False, transport=transport
        ) as client:
            response = await client.post(
                f"{base_url}/store/internal/library-exports",
                json=request.model_dump(mode="json"),
            )
        if response.status_code != 200:
            return None
        return LibraryExportResponse.model_validate_json(response.content)
    except (httpx.HTTPError, ValueError) as error:
        logger.debug(f"No Library answer from {base_url}: {error}")
        return None


async def find_peer_library(
    base_urls: Iterable[str],
    request: LibraryExportRequest,
    transport: httpx.AsyncBaseTransport | None = None,
) -> PeerLibraryTransfer | None:
    """Ask every reachable node at once and use the first that has the copy."""
    urls = tuple(base_urls)
    answers = await asyncio.gather(*(_ask(url, request, transport) for url in urls))
    for url, answer in zip(urls, answers, strict=True):
        if (
            answer is not None
            and answer.offer.artifact_model_id == request.artifact_model_id
        ):
            return PeerLibraryTransfer(url, request, answer, transport)
    return None
