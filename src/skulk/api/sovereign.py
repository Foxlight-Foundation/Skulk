"""Local desktop placement through the ordinary Skulk model and runner checks."""

from __future__ import annotations

import asyncio
import math
import secrets
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal, final

import anyio
import httpx
from fastapi import HTTPException, Request
from foxlight_model_preservation.signing import digest
from foxlight_model_preservation.storage import object_path
from loguru import logger
from pydantic import BaseModel, Field

from skulk.api.preservation_forwarding import HOP_HEADER
from skulk.api.types.api import PlaceInstanceParams
from skulk.shared.load_failure import known_load_failure
from skulk.shared.models.model_cards import get_card
from skulk.shared.types.worker.instances import InstanceFailure, InstanceId
from skulk.shared.types.worker.runners import (
    RunnerFailed,
    RunnerReady,
    RunnerRunning,
    RunnerShutdown,
    RunnerShuttingDown,
)
from skulk.store.library_source import LibraryArtifactOffer
from skulk.store.preservation_contracts import Digest, PreservationContract
from skulk.store.sovereign_desktop import DesktopConnection
from skulk.store.sovereign_library import (
    LibraryModel,
    StoreLookup,
    approved,
    browse_library,
    eligible,
    library_offers,
    local_store_lookup,
    owner_current,
    placement_identity,
    store_registry_lookup,
)
from skulk.store.sovereign_session import Connection, Progress

if TYPE_CHECKING:
    from skulk.api.main import API


class LibraryEntry(PreservationContract):
    """An opaque local review for one eligible copy. No host paths or access grants."""

    review_id: Digest
    model_id: str
    repository: str
    file_count: int | None = Field(default=None, ge=0)
    revision: str
    quantization: str
    size_bytes: int = Field(ge=0)
    requires_owner_approval: bool = False
    already_ready: bool = False
    backend_issue: Literal["no_compatible_worker", "needs_vllm_gpu"] | None = None


class LibraryPage(PreservationContract):
    """Current, deduplicated additions to Model Store, excluding installed cards."""

    models: tuple[LibraryEntry, ...]
    unavailable: int = 0


class LibrarySelection(PreservationContract):
    """Identify one saved copy in the managed Library, never a path or alias."""

    copy_id: Digest
    manifest_id: Digest


class LibraryStatus(PreservationContract):
    """Observe a prior start without submitting another placement."""

    review_id: Digest


class LibraryStart(PreservationContract):
    """Use the exact Library copy displayed in this operator's recent inventory."""

    review_id: Digest
    approve_owner_copy: bool = Field(default=False, strict=True)


def direct_library_request(request: Request) -> None:
    """Require the dashboard's own origin and never delegate a proxy's authority."""
    origins = request.headers.getlist("origin")
    if (
        origins
        and origins != [f"{request.url.scheme}://{request.headers.get('host', '')}"]
    ) or any(
        key.lower()
        in {b"forwarded", b"x-real-ip", b"cf-connecting-ip", b"true-client-ip"}
        or key.lower().startswith(b"x-forwarded-")
        for key, _ in request.headers.raw
    ):
        raise HTTPException(status_code=403, detail="direct_operator_required")


class _HostError(BaseModel):
    message: str


class _HostRefusal(BaseModel):
    error: _HostError | None = None
    detail: str | None = None


async def library_control[T: BaseModel](
    target: str,
    action: Literal[
        "", "/review", "/place", "/status", "/host/drives", "/host/review", "/host/create"
    ],
    result: type[T],
    payload: BaseModel | None = None,
    *,
    params: dict[str, str] | None = None,
) -> T:
    """Relay one typed operator control to the same host as Find, without credentials."""
    try:
        async with (
            httpx.AsyncClient(
                trust_env=False,
                follow_redirects=False,
                timeout=httpx.Timeout(80, connect=5),
            ) as client,
            client.stream(
                "GET" if payload is None else "POST",
                target.rstrip("/") + "/store/sovereign" + action,
                params=params,
                headers={HOP_HEADER: "1", "content-type": "application/json"},
                content=payload.model_dump_json().encode()
                if payload is not None
                else None,
            ) as response,
        ):
            data = bytearray()
            async for block in response.aiter_bytes():
                data.extend(block)
                if len(data) > (8 * 1024 * 1024 if not action else 65536):
                    raise HTTPException(502, "library_response_too_large")
            if response.status_code == 200:
                return result.model_validate_json(bytes(data))
            if response.status_code in {403, 409, 422}:
                # Both the standard FastAPI and Skulk error envelopes are in use.
                refusal = _HostRefusal.model_validate_json(bytes(data))
                detail = refusal.error.message if refusal.error else refusal.detail
                raise HTTPException(
                    response.status_code,
                    detail if detail and detail.isidentifier() else "placement_refused",
                )
    except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
        raise HTTPException(503, "library_host_unreachable") from exc
    except (httpx.HTTPError, ValueError) as exc:
        if action == "/place":
            raise HTTPException(503, "start_unconfirmed") from exc
        raise HTTPException(503, "library_host_unreachable") from exc
    if action == "/place":
        raise HTTPException(503, "start_unconfirmed")
    raise HTTPException(503, "library_host_unreachable")


@dataclass(frozen=True)
class _Listing:
    home: Path
    model: LibraryModel
    valid: Callable[[], bool]
    expires: float
    managed: bool = False


@dataclass(frozen=True)
class LibraryExport:
    """One artifact of an approved copy that this machine can provide."""

    offer: LibraryArtifactOffer
    archive: Path
    authorized: Callable[[], bool]

    def files(self) -> dict[str, tuple[Path, int]]:
        """Map each offered file to the archive object and size of its bytes."""
        return {
            entry.path: (self.archive / object_path(entry.sha256), entry.size_bytes)
            for entry in self.offer.files
        }


_STORE_VIEW_SECONDS = 5.0
"""How long one reading of another machine's store registry is reused."""

_STORE_VIEW_LIMIT = 30.0
"""How long that reading still counts while a newer one is not arriving."""

_DESKTOP_STORE_WAIT = 0.5
"""Sovereign waits two seconds for its first reply, so a slow store gets less."""

_DASHBOARD_STORE_WAIT = 10.0

_OPERATION_SECONDS = 24 * 3600.0
"""How long a submitted start can still be observed."""


def failed_placement(failure: InstanceFailure) -> Progress:
    """Project a retained failure onto the same safe receipt for every UI."""
    detail = (
        known_load_failure(failure.error_message)
        if failure.error_code == "runner_crashed"
        else None
    )
    return Progress(
        state="failed",
        instance_id=digest(str(failure.instance_id).encode()),
        reason=detail or failure.error_code,
    )


@final
class SovereignPlacement:
    """Bind this machine's cluster to one local account's approved Library.

    It works on every node. The Library is on this machine, Model Store may be
    on another one, and the model runs wherever ordinary placement puts it. No
    copy is added to Model Store: the running node stages one from the Library
    (see ``skulk.store.library_source``).
    """

    def __init__(self, api: API, root: Path, namespace: str) -> None:
        self._api = api
        self._root = root
        self._namespace = namespace
        self._access = asyncio.Lock()
        self._reviews: dict[str, _Listing] = {}
        self._lookup: StoreLookup | None = None
        self._lookup_read = -math.inf
        self._reading: asyncio.Task[None] | None = None
        self._connection: Connection | None = None
        self._desktop: DesktopConnection | None = None
        self._operations: dict[str, tuple[InstanceId, str, float]] = {}
        self._managed_operations: set[str] = set()
        self._seen: set[InstanceId] = set()
        """Starts the cluster has shown, so a missing one is known to have ended."""

    async def run(self) -> None:
        """Wait for a private local request. Missing identity never creates a grant."""
        try:
            while True:
                try:
                    if (self._root / "request.json").exists():
                        await self._poll()
                except (OSError, ValueError, HTTPException):
                    # Missing, stale or malformed local control cannot affect the API.
                    pass
                await anyio.sleep(0.2)
        finally:
            if self._reading is not None:
                self._reading.cancel()

    async def _poll(self) -> None:
        async with self._access:
            desktop = await self._bind()
            await self._read_store(_DESKTOP_STORE_WAIT)
            await desktop.poll()

    async def _refresh_store(self) -> None:
        """Wait for a current store view without holding up Sovereign's requests."""
        async with self._access:
            await self._bind()
        await self._read_store(_DASHBOARD_STORE_WAIT)

    async def _bind(self) -> DesktopConnection:
        identity = self._api.sovereign_connection(self._namespace)
        if identity is None:
            raise HTTPException(status_code=503, detail="no_local_identity")
        if self._connection != identity or self._desktop is None:
            self._reviews.clear()
            self._operations.clear()
            self._managed_operations.clear()
            self._seen.clear()
            self._lookup = None
            self._lookup_read = -math.inf
            if self._reading is not None:
                self._reading.cancel()
                self._reading = None
            self._connection = identity
            self._desktop = DesktopConnection(
                self._root,
                identity,
                place=self._place,
                observe=self._observe,
                eligible=self._eligible,
            )
        return self._desktop

    async def _read_store(self, wait: float) -> None:
        """Learn what Model Store holds, wherever it is hosted.

        An unreachable store leaves no view, so no copy is offered for start
        until it answers. Connecting Sovereign does not depend on it: a reading
        that takes longer than ``wait`` seconds carries on in the background.
        """
        store = self._api.local_model_store()
        if store is not None:
            self._lookup = local_store_lookup(store)
            return
        if self._reading is None:
            if time.monotonic() - self._lookup_read < _STORE_VIEW_SECONDS:
                return
            self._reading = asyncio.create_task(self._fetch_store())
        await asyncio.wait({self._reading}, timeout=wait)
        if time.monotonic() - self._lookup_read > _STORE_VIEW_LIMIT:
            self._lookup = None

    async def _fetch_store(self) -> None:
        try:
            entries = await self._api.model_store_entries()
            self._lookup = None if entries is None else store_registry_lookup(entries)
            self._lookup_read = time.monotonic()
        finally:
            if self._reading is asyncio.current_task():
                self._reading = None

    def owns_review(self, key: str) -> bool:
        """Keep locally issued reviews on this node when the store is remote."""
        return key in self._reviews or key in self._operations

    async def _sources(
        self, desktop: DesktopConnection, *, managed_only: bool = False
    ) -> tuple[list[tuple[Path, Callable[[], bool], bool]], int]:
        """List this machine's readable Libraries and how many are unavailable."""
        sources: list[tuple[Path, Callable[[], bool], bool]] = []
        managed = await self._api.managed_library_home()
        if managed is not None:
            sources.append((managed, lambda: True, True))
        if managed_only:
            return sources, 0
        try:
            grant = await asyncio.to_thread(desktop.library_access)
        except (ValueError, OSError):
            return sources, 1
        if grant:
            sources.append((grant[0], lambda: desktop.library_access() == grant, False))
        return sources, 0

    async def inventory(self, *, managed_only: bool = False) -> LibraryPage:
        """Review only metadata, keeping owner credentials off the dashboard."""
        await self._refresh_store()
        async with self._access:
            desktop = await self._bind()
            lookup = self._lookup
            now = time.monotonic()
            self._reviews = {k: v for k, v in self._reviews.items() if v.expires > now}
            sources, unavailable = await self._sources(
                desktop, managed_only=managed_only
            )
            seen: set[str] = set()
            entries: list[LibraryEntry] = []
            for home, valid, managed in sources:
                try:
                    models, skipped = await asyncio.to_thread(
                        browse_library, home, self._eligible
                    )
                    if not await asyncio.to_thread(valid):
                        continue
                    unavailable += skipped
                except (ValueError, OSError):
                    unavailable += 1
                    continue
                for model in models:
                    alias = str(model.card.model_id)
                    if model.placement_id in seen or (
                        lookup is not None
                        and await asyncio.to_thread(lookup, alias) is not None
                        and (
                            model.owner_copy is None
                            or get_card(model.card.model_id) is not None
                        )
                    ):
                        continue
                    seen.add(model.placement_id)
                    entries.append(self._review(home, model, valid, managed=managed))
            return LibraryPage(models=tuple(entries), unavailable=unavailable)

    def _review(
        self,
        home: Path,
        model: LibraryModel,
        valid: Callable[[], bool],
        *,
        managed: bool = False,
        explicit: bool = False,
    ) -> LibraryEntry:
        issue: Literal["no_compatible_worker", "needs_vllm_gpu"] | None = None
        try:
            self._api.check_sovereign_backend(model.card)
        except HTTPException as error:
            if (
                explicit
                or error.status_code != 409
                or error.detail not in ("no_compatible_worker", "needs_vllm_gpu")
            ):
                raise
            issue = error.detail
        key = secrets.token_hex(32)
        while len(self._reviews) >= 1024:
            del self._reviews[next(iter(self._reviews))]
        self._reviews[key] = _Listing(
            home, model, valid, time.monotonic() + 600, managed
        )
        return LibraryEntry(
            review_id=key,
            backend_issue=issue,
            model_id=str(model.card.model_id),
            repository=str(model.card.artifact_repository),
            file_count=len(model.card.artifact_bundle.files)
            + sum(len(c.member.files) for c in model.closure[1:])
            if model.card.artifact_bundle
            else None,
            requires_owner_approval=model.owner_copy is not None,
            already_ready=explicit and self._ready(model.placement_id),
            revision=model.card.source_revision or "",
            quantization=model.card.quantization or "",
            size_bytes=sum(f.size_bytes for f in model.card.artifact_bundle.files)
            + sum(f.size for c in model.closure[1:] for f in c.member.files)
            if model.card.artifact_bundle
            else 0,
        )

    def _ready(self, placement_id: str) -> bool:
        """Only a complete set of live runners for this exact card is ready."""
        state = self._api.state
        for instance in state.instances.values():
            shards = instance.shard_assignments.runner_to_shard
            if shards and all(
                placement_identity(shard.model_card) == placement_id
                and isinstance(state.runners.get(runner), (RunnerReady, RunnerRunning))
                for runner, shard in shards.items()
            ):
                return True
        return False

    async def review_managed(self, selection: LibrarySelection) -> LibraryEntry:
        """Bind the operator's exact receipt, including a previously staged copy."""
        await self._refresh_store()
        async with self._access:
            await self._bind()
            home = await self._api.managed_library_home()
            if home is None:
                raise HTTPException(status_code=409, detail="library_not_local")
            try:
                models, skipped = await asyncio.to_thread(
                    browse_library,
                    home,
                    lambda _: True,
                    exact=(selection.copy_id, selection.manifest_id),
                )
            except (OSError, ValueError) as error:
                raise HTTPException(
                    status_code=409, detail="library_unavailable"
                ) from error
            if len(models) != 1 or skipped:
                raise HTTPException(status_code=409, detail="copy_unavailable")
            model = models[0]
            if not await asyncio.to_thread(self._eligible, model):
                raise HTTPException(status_code=409, detail="placement_conflict")
            return self._review(home, model, lambda: True, managed=True, explicit=True)

    async def status(
        self, request: LibraryStatus, *, managed_only: bool = False
    ) -> Progress:
        """Only observe operations from this connection, even after review expiry."""
        async with self._access:
            await self._bind()
            if request.review_id not in self._operations or (
                managed_only and request.review_id not in self._managed_operations
            ):
                # A reply may have been lost before the placement was recorded.
                raise HTTPException(409, "start_unconfirmed")
            return await self._observe(request.review_id)

    async def export(
        self, artifact_model_id: str, placement_id: str
    ) -> LibraryExport | None:
        """Provide one artifact of a copy this cluster has approved to run.

        Args:
            artifact_model_id: Alias of the model, or of one of its companions.
            placement_id: Identity of the approved card that owns the artifact.

        Returns:
            The exact files and their archive, or ``None`` when no connected
            Library on this machine holds that approved copy.
        """
        async with self._access:
            try:
                desktop = await self._bind()
            except HTTPException:
                return None
            sources, _ = await self._sources(desktop)
        for home, valid, _ in sources:
            try:
                models, _ = await asyncio.to_thread(
                    browse_library,
                    home,
                    lambda model: model.placement_id == placement_id
                    and approved(model),
                )
                for model in models:
                    offer = library_offers(model).get(artifact_model_id)
                    if offer is None or not await asyncio.to_thread(valid):
                        continue
                    return LibraryExport(
                        offer, model.source, self._still_allowed(model, valid)
                    )
            except (ValueError, OSError):
                continue
        return None

    @staticmethod
    def _still_allowed(
        model: LibraryModel, valid: Callable[[], bool]
    ) -> Callable[[], bool]:
        def allowed() -> bool:
            try:
                return valid() and (
                    model.owner_copy is None or owner_current(model.owner_copy)
                )
            except (ValueError, OSError):
                return False

        return allowed

    async def start(
        self, request: LibraryStart, *, managed_only: bool = False
    ) -> Progress:
        """Revalidate the exact selection and its grant before normal placement."""
        await self._refresh_store()
        async with self._access:
            await self._bind()
            review = self._reviews.get(request.review_id)
            if review is None or review.expires <= time.monotonic():
                raise HTTPException(status_code=409, detail="review_expired")
            if managed_only and not review.managed:
                raise HTTPException(status_code=403, detail="direct_operator_required")
            if review.managed and await self._api.managed_library_home() != review.home:
                raise HTTPException(status_code=409, detail="library_unavailable")
            model = review.model
            if (model.owner_copy is not None) != request.approve_owner_copy:
                raise HTTPException(status_code=403, detail="approval_mismatch")
            try:
                if not await asyncio.to_thread(review.valid):
                    raise ValueError
                # Refresh against the journal, so an orphaned directory cannot
                # keep a removed receipt placeable.
                current, _ = await asyncio.to_thread(
                    browse_library,
                    review.home,
                    self._eligible,
                    exact=(model.identity.copy_id, model.identity.manifest_id),
                )
                if not any(item == model for item in current):
                    raise ValueError
                self._api.check_sovereign_backend(model.card)
                progress = await self._submit(model, request.review_id, review.valid)
                if review.managed and request.review_id in self._operations:
                    self._managed_operations.intersection_update(self._operations)
                    self._managed_operations.add(request.review_id)
                return progress
            except (OSError, ValueError) as error:
                raise HTTPException(
                    status_code=409, detail="selection_changed"
                ) from error

    def _eligible(self, model: LibraryModel) -> bool:
        lookup = self._lookup
        return lookup is not None and eligible(lookup, model)

    async def _place(self, model: LibraryModel, operation: str) -> Progress:
        if self._desktop is None:
            return Progress(state="failed")
        return await self._submit(model, operation, self._desktop.authorized)

    async def _previous(self, operation: str, placement_id: str) -> Progress | None:
        """A retry observes its original placement even after startup times out."""
        prior = self._operations.get(operation)
        if prior is not None:
            if prior[1] != placement_id:
                return Progress(state="failed")
            return await self._observe(operation)
        # Another view can review this card while the master is still placing
        # it. Only a fresh review after the startup deadline may try again.
        for pending in tuple(self._operations.values()):
            if pending[1] == placement_id and time.monotonic() - pending[2] < 300:
                self._operations[operation] = pending
                progress = await self._observe(operation)
                if progress.state != "failed":
                    return progress
                # Settled: a fresh approval may start this copy again now.
                del self._operations[operation]
        return None

    async def _submit(
        self, model: LibraryModel, operation: str, authorized: Callable[[], bool]
    ) -> Progress:
        if not await asyncio.to_thread(self._eligible, model):
            return Progress(state="failed")
        if self._connection != self._api.sovereign_connection(self._namespace):
            return Progress(state="failed")
        if not await asyncio.to_thread(authorized):
            return Progress(state="failed")
        previous = await self._previous(operation, model.placement_id)
        if previous is not None:
            return previous
        for instance_id, instance in self._api.state.instances.items():
            shards = instance.shard_assignments.runner_to_shard
            if shards and all(
                placement_identity(s.model_card) == model.placement_id
                for s in shards.values()
            ):
                self._operations[operation] = (
                    instance_id,
                    model.placement_id,
                    time.monotonic(),
                )
                return await self._observe(operation)
        target = self._connection
        try:

            def still_authorized() -> bool:
                return (
                    target is not None
                    and self._api.sovereign_connection(self._namespace) == target
                    and authorized()
                    and (model.owner_copy is None or owner_current(model.owner_copy))
                )

            if model.owner_copy:
                await self._api.approve_sovereign_card(model.card, still_authorized)
            response = await self._api.place_sovereign_instance(
                PlaceInstanceParams(model_id=model.card.model_id),
                model.placement_id,
                still_authorized,
            )
        except (OSError, ValueError, HTTPException) as error:
            logger.warning(
                f"Sovereign could not start {model.card.model_id}: "
                f"{error.detail if isinstance(error, HTTPException) else error}"
            )
            return Progress(state="failed", reason="placement_failed")
        self._operations = {
            k: v
            for k, v in self._operations.items()
            if time.monotonic() - v[2] < _OPERATION_SECONDS
        }
        self._operations[operation] = (
            response.instance_id,
            model.placement_id,
            time.monotonic(),
        )
        return await self._observe(operation)

    async def _observe(self, operation: str) -> Progress:
        pending = self._operations.get(operation)
        if not pending:
            return Progress(state="failed")
        instance_id, card_id, began = pending
        reference = digest(str(instance_id).encode())
        instance = self._api.state.instances.get(instance_id)
        if instance is None:
            for failure in self._api.state.instance_failures:
                if failure.instance_id == instance_id:
                    return failed_placement(failure)
            if instance_id in self._seen:
                return Progress(state="failed", instance_id=reference)
        if instance is not None:
            self._seen.add(instance_id)
            assignments = instance.shard_assignments
            shards = assignments.runner_to_shard
            if not shards or any(
                placement_identity(s.model_card) != card_id for s in shards.values()
            ):
                return Progress(state="failed", instance_id=reference)
            statuses = [self._api.state.runners.get(key) for key in shards]
            if all(
                isinstance(status, (RunnerReady, RunnerRunning)) for status in statuses
            ):
                return Progress(state="ready", instance_id=reference)
            retrying = False
            for status in statuses:
                if isinstance(status, RunnerFailed):
                    detail = known_load_failure(status.error_message)
                    if detail and detail.incompatible:
                        return Progress(
                            state="failed", instance_id=reference, reason=detail
                        )
                    # A retryable load may still succeed. Older workers can
                    # also report failures without a recognized diagnosis.
                    retrying = True
            if retrying:
                return Progress(state="starting", instance_id=reference)
            if any(
                isinstance(status, (RunnerShutdown, RunnerShuttingDown))
                for status in statuses
            ):
                return Progress(state="failed", instance_id=reference)
            # The cluster accepted this start. Copying a large model from the
            # Library can outlast any fixed limit, and a real failure is
            # reported above.
            return Progress(state="starting", instance_id=reference)
        return Progress(
            state="starting" if time.monotonic() - began < 300 else "failed",
            instance_id=reference,
        )
