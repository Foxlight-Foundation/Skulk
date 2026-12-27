"""Read an approved Sovereign Library copy from this machine or a cluster peer."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable, Iterable
from contextlib import aclosing
from pathlib import Path
from typing import TYPE_CHECKING, Final, final
from urllib.parse import quote

import httpx
from loguru import logger

from skulk.api.types import LibraryExportRequest, LibraryExportResponse

if TYPE_CHECKING:
    from skulk.api.sovereign import LibraryExport
from skulk.shared.models.model_cards import ModelCard
from skulk.shared.types.common import NodeId
from skulk.shared.types.state import State
from skulk.store.installed_cards import InstalledFileManifestEntry
from skulk.store.library_source import (
    LibraryArtifactOffer,
    LibrarySource,
    LibraryTransfer,
    LibraryTransferError,
)
from skulk.store.sovereign_library import placement_identity
from skulk.utils.info_gatherer.net_profile import (
    SWEEP_ATTEMPTS,
    SWEEP_TIMEOUT_SECONDS,
    check_reachable,
)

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
        try:
            response = await _ask(self._base_url, self._request, self._transport)
        except LibraryTransferError as error:
            raise OSError(str(error)) from error
        if response is None or response.offer != self.offer:
            raise OSError("the Library no longer offers this copy")
        self._token = response.capability_token


async def _ask(
    base_url: str,
    request: LibraryExportRequest,
    transport: httpx.AsyncBaseTransport | None = None,
) -> LibraryExportResponse | None:
    """Ask one node. No answer or a refusal means it has no such copy.

    Raises:
        LibraryTransferError: When the node has the copy but cannot read it.
    """
    try:
        async with httpx.AsyncClient(
            timeout=_ASK_TIMEOUT, trust_env=False, transport=transport
        ) as client:
            response = await client.post(
                f"{base_url}/store/internal/library-exports",
                json=request.model_dump(mode="json"),
            )
        if response.status_code == 409:
            raise LibraryTransferError("the Library copy's files cannot be read")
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
    """Ask every reachable node at once and use the first that has the copy.

    Raises:
        LibraryTransferError: When a node has the copy but cannot read it and no
            other node offers it. The model must not be downloaded instead.
    """
    urls = tuple(base_urls)
    answers = await asyncio.gather(
        *(_ask(url, request, transport) for url in urls), return_exceptions=True
    )
    failure: LibraryTransferError | None = None
    for url, answer in zip(urls, answers, strict=True):
        if isinstance(answer, LibraryTransferError):
            failure = answer
        elif isinstance(answer, BaseException):
            raise answer
        elif (
            answer is not None
            and answer.offer.artifact_model_id == request.artifact_model_id
        ):
            return PeerLibraryTransfer(url, request, answer, transport)
    if failure is not None:
        raise failure
    return None


def peer_library_source(node_id: NodeId, state: Callable[[], State]) -> LibrarySource:
    """Build the Library source for a worker that runs without an API.

    Such a node hosts no Library, but it is an ordinary placement target, so it
    must still find an approved copy on its peers.

    Args:
        node_id: This node, named as the reader of any copy it is offered.
        state: Returns the worker's current cluster view.
    """

    async def source(artifact_model_id: str, card: ModelCard) -> LibraryTransfer | None:
        placement_id = placement_identity(card)
        if placement_id is None or card.artifact_bundle is None:
            return None
        view = state()
        urls: dict[NodeId, str] = {}
        async with aclosing(
            check_reachable(
                view.topology,
                node_id,
                view.node_network,
                attempts=SWEEP_ATTEMPTS,
                timeout_seconds=SWEEP_TIMEOUT_SECONDS,
            )
        ) as reachable:
            async for address, peer in reachable:
                host = f"[{address}]" if ":" in address else address
                urls.setdefault(peer, f"http://{host}:52415")
        return await find_peer_library(
            urls.values(),
            LibraryExportRequest(
                artifact_model_id=artifact_model_id,
                placement_id=placement_id,
                target_node_id=str(node_id),
            ),
        )

    return source
