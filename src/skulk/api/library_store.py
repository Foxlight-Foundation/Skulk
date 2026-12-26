# pyright: reportUnusedFunction=false
"""Connect a Library to the cluster's Model Store on another computer.

The Library's computer asks for the store's index, reads models through the
ordinary store client, and hands prepared restores to the store's computer,
which fetches and publishes them. A restore is one streamed request, so losing
either computer ends it without leaving a job behind.
"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable
from pathlib import Path
from typing import Final, final
from urllib.parse import quote

import anyio
import httpx
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse
from loguru import logger
from pydantic import ValidationError

from skulk.shared.types.common import NodeId
from skulk.store.library_store import (
    Fetch,
    PreparedFile,
    Progress,
    RestoreHandoff,
    StoreEvidence,
    StoreRestore,
    StoreRestoreProgress,
    StoreRestoreRequest,
    StoreSnapshot,
    prepared_files,
    remove_stopped_restores,
    store_evidence,
    store_snapshot,
)
from skulk.store.model_store import ModelStore, StoreModelEntry
from skulk.store.model_store_client import ModelStoreClient
from skulk.store.peer_exports import ArtifactExportManager
from skulk.store.preservation_journal import PreservationHostError
from skulk.utils.fs import run_to_end

SNAPSHOT_SECONDS: Final = 5.0
"""How long one index reading is reused, so page polling does not refetch it."""
RESTORE_SECONDS: Final = 24 * 3600.0
"""Lifetime of access to a prepared model. It ends with the restore anyway."""
PROGRESS_SECONDS: Final = 1.0
MAX_REQUEST_BYTES: Final = 8 * 1024 * 1024

_ASK_TIMEOUT: Final = httpx.Timeout(connect=3.0, read=30.0, write=10.0, pool=5.0)
_STREAM_TIMEOUT: Final = httpx.Timeout(connect=5.0, read=60.0, write=30.0, pool=5.0)


@final
class PeerModelStore:
    """The Model Store as seen from the Library's computer."""

    def __init__(
        self,
        node_id: NodeId,
        exports: ArtifactExportManager,
        *,
        client: Callable[[], ModelStoreClient | None],
        host: Callable[[], Awaitable[tuple[NodeId, str] | None]],
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        """Create the connection without contacting the store.

        Args:
            node_id: This node, named as the source of prepared models.
            exports: Issues access to prepared files for the store's node.
            client: Returns the store client this node uses for its models.
            host: Finds the store's node and API address.
            transport: HTTP transport override for tests.
        """
        self._node_id = node_id
        self._exports = exports
        self._client = client
        self._host = host
        self._transport = transport
        self._snapshot: tuple[StoreSnapshot, float] | None = None
        self._lock = asyncio.Lock()

    async def _address(self) -> tuple[NodeId, str]:
        found = await self._host()
        if found is None:
            raise PreservationHostError(
                "model_store_not_configured"
                if self._client() is None
                else "model_store_unreachable"
            )
        return found

    async def snapshot(self, *, fresh: bool = True) -> StoreSnapshot:
        """Return the store's index, reused briefly while a page polls."""
        async with self._lock:
            if (
                not fresh
                and self._snapshot is not None
                and self._snapshot[1] > time.monotonic()
            ):
                return self._snapshot[0]
            _, url = await self._address()
            try:
                async with httpx.AsyncClient(
                    timeout=_ASK_TIMEOUT, trust_env=False, transport=self._transport
                ) as client:
                    response = await client.get(url + "/store/internal/library-store")
                _ = response.raise_for_status()
                value = StoreSnapshot.model_validate_json(response.content)
            except (httpx.HTTPError, ValidationError) as error:
                logger.warning(f"The Model Store did not answer the Library: {error}")
                raise PreservationHostError("model_store_unreachable") from error
            self._snapshot = (value, time.monotonic() + SNAPSHOT_SECONDS)
            return value

    async def stage(
        self, entry: StoreModelEntry, root: Path, progress: Progress
    ) -> Path:
        """Copy one installed model from the store into a private folder."""
        client = self._client()
        if client is None:
            raise PreservationHostError("model_store_unreachable")
        try:
            return await client.stage_shard(
                entry.model_id,
                root,
                progress,
                entry.source_revision,
                create_root=False,
            )
        except (ValueError, OSError):
            raise
        except Exception as error:
            # The store client raises its own transport and missing-model types.
            logger.warning(f"Could not copy a model for the Library: {error}")
            raise PreservationHostError("model_store_unreachable") from error

    async def evidence(self, model_id: str) -> StoreEvidence:
        """Return the original evidence kept beside one installed model."""
        _, url = await self._address()
        try:
            async with httpx.AsyncClient(
                timeout=_ASK_TIMEOUT, trust_env=False, transport=self._transport
            ) as client:
                response = await client.get(
                    url + "/store/internal/library-evidence",
                    params={"model_id": model_id},
                )
            _ = response.raise_for_status()
            return StoreEvidence.model_validate_json(response.content)
        except (httpx.HTTPError, ValidationError) as error:
            logger.warning(f"The Model Store did not send a model's proof: {error}")
            raise PreservationHostError("model_store_unreachable") from error

    async def restore(self, handoff: RestoreHandoff, progress: Progress) -> None:
        """Ask the store's computer to publish a prepared model, and wait."""
        node_id, url = await self._address()
        # The prepared folder is deleted once this returns or is cancelled.
        found = await run_to_end(prepared_files, handoff.home)
        sizes = await run_to_end(
            lambda: {name: path.stat().st_size for name, path in found.items()}
        )
        active = True
        grant = await run_to_end(
            lambda: self._exports.issue_files(
                {name: (path, sizes[name]) for name, path in found.items()},
                target_node_id=str(node_id),
                authorized=lambda: active,
                lifetime_seconds=RESTORE_SECONDS,
            )
        )
        body = StoreRestoreRequest(
            job_id=handoff.job_id,
            source_node_id=str(self._node_id),
            capability_token=grant.token,
            files=tuple(
                PreparedFile(path=name, size_bytes=size) for name, size in sizes.items()
            ),
            manifest_id=handoff.manifest_id,
            trust=handoff.trust,
            historical=handoff.historical,
            deletions=handoff.deletions,
            existing_companions=handoff.existing_companions,
        )
        try:
            async with (
                httpx.AsyncClient(
                    timeout=_STREAM_TIMEOUT, trust_env=False, transport=self._transport
                ) as client,
                client.stream(
                    "POST",
                    url + "/store/internal/library-restores",
                    content=body.model_dump_json().encode(),
                    headers={"content-type": "application/json"},
                ) as response,
            ):
                if response.status_code != 200:
                    raise PreservationHostError("model_store_refused_restore")
                async for line in response.aiter_lines():
                    update = StoreRestoreProgress.model_validate_json(line)
                    if update.error_code is not None:
                        raise PreservationHostError(update.error_code)
                    if update.done:
                        self._snapshot = None
                        return
                    await progress(update.received_bytes, sum(sizes.values()))
            raise PreservationHostError("model_store_unreachable")
        except (httpx.HTTPError, ValidationError) as error:
            raise PreservationHostError("model_store_unreachable") from error
        finally:
            active = False


def library_fetch(
    base_url: str,
    node_id: NodeId,
    token: str,
    transport: httpx.AsyncBaseTransport | None = None,
) -> Fetch:
    """Read prepared files from the Library's computer.

    Args:
        base_url: That computer's API address.
        node_id: This node, which the access is bound to.
        token: Access to exactly the prepared files.
        transport: HTTP transport override for tests.
    """

    async def fetch(file: PreparedFile, offset: int) -> AsyncGenerator[bytes]:
        headers = {"X-Skulk-Store-Node": str(node_id), "Accept-Encoding": "identity"}
        if offset:
            headers["Range"] = f"bytes={offset}-"
        try:
            async with (
                httpx.AsyncClient(
                    timeout=_STREAM_TIMEOUT, trust_env=False, transport=transport
                ) as client,
                client.stream(
                    "GET",
                    f"{base_url}/store/internal/exports/{token}/"
                    f"{quote(file.path, safe='/')}",
                    headers=headers,
                ) as response,
            ):
                if response.status_code != (206 if offset else 200):
                    raise OSError(f"the Library answered HTTP {response.status_code}")
                async for chunk in response.aiter_bytes(1024 * 1024):
                    yield chunk
        except httpx.HTTPError as error:
            raise OSError(str(error) or type(error).__name__) from error

    return fetch


def create_library_store_router(
    node_id: NodeId,
    store: Callable[[], ModelStore | None],
    custom_cards: Path,
    *,
    authorize_read: Callable[[Request], None],
    authorize_source: Callable[[Request, str], None],
    library_url: Callable[[NodeId], Awaitable[str | None]],
    transport: httpx.AsyncBaseTransport | None = None,
) -> APIRouter:
    """Mount what the Model Store's computer answers for a Library elsewhere.

    Args:
        node_id: This node.
        store: Returns the Model Store this node hosts, if any.
        custom_cards: Folder of this node's own model cards.
        authorize_read: Admits other computers of this cluster.
        authorize_source: Admits a caller only from the node it names.
        library_url: Returns the address of the node holding the Library, or
            ``None`` when the named node does not hold it.
        transport: HTTP transport override for tests.
    """
    router = APIRouter(prefix="/store/internal", tags=["Store Internal"])
    one_at_a_time = asyncio.Lock()

    def hosted() -> ModelStore:
        found = store()
        if found is None:
            raise HTTPException(409, "model_store_on_another_computer")
        return found

    @router.get(
        "/library-store",
        summary="Describe the Model Store to the Library's computer",
        description="Internal fleet endpoint. Returns installed records, deletions a restore must confirm, and free space. Only the Model Store's computer answers.",
    )
    async def library_store(request: Request) -> StoreSnapshot:
        authorize_read(request)
        found = hosted()
        if not one_at_a_time.locked():
            # A crashed restore's files would count as used space, and could
            # refuse every new one before it starts.
            async with one_at_a_time:
                await run_to_end(remove_stopped_restores, found)
        return await asyncio.to_thread(store_snapshot, found)

    @router.get(
        "/library-evidence",
        summary="Read a restored model's original evidence",
        description="Internal fleet endpoint. Returns the signed evidence kept beside a model that was restored from a saved copy, so that saving it again keeps its original card and proof. Empty for any other model. Only the Model Store's computer answers.",
    )
    async def library_evidence(request: Request, model_id: str) -> StoreEvidence:
        authorize_read(request)
        return await asyncio.to_thread(store_evidence, hosted(), model_id)

    @router.post(
        "/library-restores",
        summary="Fetch and publish a model the Library prepared",
        description="Internal fleet endpoint, accepted only from the computer that holds the Library. Fetches the prepared files, verifies every byte and publishes them to the Model Store. Streams one JSON progress object per line, ending with done or error_code. Closing the request before publication stops the restore and removes its files.",
        response_class=StreamingResponse,
    )
    async def library_restore(request: Request) -> StreamingResponse:
        authorize_read(request)
        data = bytearray()
        async for chunk in request.stream():
            data.extend(chunk)
            if len(data) > MAX_REQUEST_BYTES:
                raise HTTPException(413, "restore_request_too_large")
        try:
            body = StoreRestoreRequest.model_validate_json(bytes(data))
        except ValidationError as error:
            raise HTTPException(422, "invalid_restore_request") from error
        authorize_source(request, body.source_node_id)
        target = hosted()
        url = await library_url(NodeId(body.source_node_id))
        if url is None:
            raise HTTPException(403, "library_host_changed")
        restore = StoreRestore(target, custom_cards, body)
        fetch = library_fetch(url, node_id, body.capability_token, transport)

        async def work() -> None:
            async with one_at_a_time:
                await restore.run(fetch)

        async def lines() -> AsyncIterator[str]:
            task = asyncio.create_task(work())
            try:
                while not (await asyncio.wait({task}, timeout=PROGRESS_SECONDS))[0]:
                    yield _line(
                        StoreRestoreProgress(received_bytes=restore.received_bytes)
                    )
                yield _line(_outcome(task, restore.received_bytes))
            finally:
                # A commit that began must finish: stopping it halfway could
                # leave the store's index and card disagreeing.
                if not restore.publishing:
                    _ = task.cancel()
                with anyio.CancelScope(shield=True):
                    _ = await asyncio.wait({task})
                if not task.cancelled():
                    _ = task.exception()

        return StreamingResponse(lines(), media_type="application/x-ndjson")

    return router


def _line(value: StoreRestoreProgress) -> str:
    return json.dumps(value.model_dump(mode="json"), separators=(",", ":")) + "\n"


def _outcome(task: asyncio.Task[None], received: int) -> StoreRestoreProgress:
    error = None if task.cancelled() else task.exception()
    if error is None and not task.cancelled():
        return StoreRestoreProgress(received_bytes=received, done=True)
    logger.warning(f"Library restore to the Model Store failed: {error}")
    code = (
        error.code
        if isinstance(error, PreservationHostError)
        else "storage_error"
        if isinstance(error, OSError)
        else "invalid_or_unsafe"
        if isinstance(error, ValueError)
        else "operation_failed"
    )
    return StoreRestoreProgress(received_bytes=received, error_code=code)
