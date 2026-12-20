"""Local desktop placement through the ordinary Skulk model and runner checks."""

from __future__ import annotations

import asyncio
import secrets
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, final

import anyio
from fastapi import HTTPException
from foxlight_model_preservation.signing import digest
from pydantic import Field

from skulk.api.types.api import PlaceInstanceParams
from skulk.shared.models.model_cards import get_card
from skulk.shared.types.worker.instances import InstanceId
from skulk.shared.types.worker.runners import (
    RunnerFailed,
    RunnerReady,
    RunnerRunning,
    RunnerShutdown,
    RunnerShuttingDown,
)
from skulk.store.preservation_contracts import Digest, PreservationContract
from skulk.store.preservation_host import PreservationHost
from skulk.store.preservation_io import PreservationIO
from skulk.store.sovereign_desktop import DesktopConnection
from skulk.store.sovereign_library import (
    LibraryModel,
    browse_library,
    eligible,
    owner_current,
    placement_identity,
    stage_copy,
)
from skulk.store.sovereign_session import Connection, Progress

if TYPE_CHECKING:
    from skulk.api.main import API


class LibraryEntry(PreservationContract):
    """An opaque local review for one eligible copy. No host paths or access grants."""

    review_id: Digest
    model_id: str
    revision: str
    quantization: str
    size_bytes: int = Field(ge=0)
    requires_owner_approval: bool = False


class LibraryPage(PreservationContract):
    """Current, deduplicated additions to Model Store, excluding installed cards."""

    models: tuple[LibraryEntry, ...]
    unavailable: int = 0


class LibraryStart(PreservationContract):
    """Use the exact Library copy displayed in this operator's recent inventory."""

    review_id: Digest
    approve_owner_copy: bool = Field(default=False, strict=True)


@dataclass(frozen=True)
class _Listing:
    home: Path
    model: LibraryModel
    valid: Callable[[], bool]
    expires: float


@final
class SovereignPlacement:
    """Bind one live cluster and store to one local account's approved Library."""

    def __init__(self, api: API, root: Path, namespace: str) -> None:
        self._api = api
        self._root = root
        self._namespace = namespace
        self._access = asyncio.Lock()
        self._reviews: dict[str, _Listing] = {}
        self._host: PreservationHost | None = None
        self._connection: Connection | None = None
        self._desktop: DesktopConnection | None = None
        self._operations: dict[str, tuple[InstanceId, str, float]] = {}

    async def run(self) -> None:
        """Wait for a private local request. Missing identity never creates a grant."""
        while True:
            try:
                if (self._root / "request.json").exists():
                    await self._poll()
            except (OSError, ValueError, HTTPException):
                # Missing, stale or malformed local control cannot affect the API.
                pass
            await anyio.sleep(0.2)

    async def _poll(self) -> None:
        async with self._access:
            desktop = await self._bind()
            await desktop.poll()

    async def _bind(self) -> DesktopConnection:
        try:
            host = await self._api.preservation_host()
            identity = self._api.sovereign_connection(self._namespace)
        except (OSError, ValueError) as error:
            raise HTTPException(
                status_code=503, detail="sovereign_disconnected"
            ) from error
        if identity is None:
            raise HTTPException(status_code=503, detail="no_local_identity")
        if (
            self._host is not host
            or self._connection != identity
            or self._desktop is None
        ):
            self._reviews.clear()
            self._operations.clear()
            self._host = host
            self._connection = identity
            self._desktop = DesktopConnection(
                self._root,
                identity,
                place=self._place,
                observe=self._observe,
                eligible=self._eligible,
            )
        return self._desktop

    async def inventory(self) -> LibraryPage:
        """Review only metadata, keeping owner credentials off the dashboard."""
        async with self._access:
            desktop = await self._bind()
            host = self._host
            if not host:
                raise HTTPException(status_code=503)
            now = time.monotonic()
            self._reviews = {k: v for k, v in self._reviews.items() if v.expires > now}
            sources: list[tuple[Path, Callable[[], bool]]] = [
                (host.root / "sovereign-find", lambda: True)
            ]
            unavailable = 0
            try:
                grant = await asyncio.to_thread(desktop.library_access)
                if grant:
                    sources.append(
                        (grant[0], lambda: desktop.library_access() == grant)
                    )
            except (ValueError, OSError):
                unavailable += 1
            seen: set[str] = set()
            entries: list[LibraryEntry] = []
            for home, valid in sources:
                try:
                    models, skipped = await asyncio.to_thread(
                        browse_library, home, host.store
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
                        await asyncio.to_thread(host.store.get_store_path, alias)
                        is not None
                        and (
                            model.owner_copy is None
                            or get_card(model.card.model_id) is not None
                        )
                    ):
                        continue
                    seen.add(model.placement_id)
                    key = secrets.token_hex(32)
                    while len(self._reviews) >= 1024:
                        del self._reviews[next(iter(self._reviews))]
                    self._reviews[key] = _Listing(home, model, valid, now + 600)
                    entries.append(
                        LibraryEntry(
                            review_id=key,
                            model_id=alias,
                            requires_owner_approval=model.owner_copy is not None,
                            revision=model.card.source_revision or "",
                            quantization=model.card.quantization or "",
                            size_bytes=sum(
                                f.size_bytes for f in model.card.artifact_bundle.files
                            )
                            + sum(
                                f.size
                                for c in model.closure[1:]
                                for f in c.member.files
                            )
                            if model.card.artifact_bundle
                            else 0,
                        )
                    )
            return LibraryPage(models=tuple(entries), unavailable=unavailable)

    async def start(self, request: LibraryStart) -> Progress:
        """Revalidate the exact selection and its grant before normal placement."""
        async with self._access:
            await self._bind()
            review = self._reviews.get(request.review_id)
            if review is None or review.expires <= time.monotonic():
                raise HTTPException(status_code=409, detail="review_expired")
            model = review.model
            if (model.owner_copy is not None) != request.approve_owner_copy:
                raise HTTPException(status_code=403, detail="approval_mismatch")
            try:
                if not await asyncio.to_thread(review.valid):
                    raise ValueError
                # Refresh against the journal, so an orphaned directory cannot
                # keep a removed receipt placeable.
                if self._host is None:
                    raise ValueError
                home = review.home
                current, _ = await asyncio.to_thread(
                    browse_library, home, self._host.store
                )
                if not any(item == model for item in current):
                    raise ValueError
                return await self._submit(model, request.review_id, review.valid)
            except (OSError, ValueError) as error:
                raise HTTPException(
                    status_code=409, detail="selection_changed"
                ) from error

    def _eligible(self, model: LibraryModel) -> bool:
        return self._host is not None and eligible(self._host.store, model)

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
        for pending in self._operations.values():
            if pending[1] == placement_id and time.monotonic() - pending[2] < 300:
                self._operations[operation] = pending
                return await self._observe(operation)
        return None

    async def _submit(
        self, model: LibraryModel, operation: str, authorized: Callable[[], bool]
    ) -> Progress:
        if (
            self._host is not await self._api.preservation_host()
            or not await asyncio.to_thread(self._eligible, model)
        ):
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
        host, desktop = self._host, self._desktop
        if host is None or desktop is None:
            return Progress(state="failed")
        try:
            async with host.store.preservation_lease():
                io = PreservationIO()
                try:
                    await io.run(lambda: stage_copy(host.store, model, authorized))
                finally:
                    await io.close()
            if (
                host is not await self._api.preservation_host()
                or self._connection != self._api.sovereign_connection(self._namespace)
            ):
                return Progress(state="failed")
            target = self._connection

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
        except (OSError, ValueError, HTTPException):
            return Progress(state="failed")
        self._operations = {
            k: v for k, v in self._operations.items() if time.monotonic() - v[2] < 600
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
        if instance is None and any(
            failure.instance_id == instance_id
            for failure in self._api.state.instance_failures
        ):
            return Progress(state="failed", instance_id=reference)
        if instance is not None:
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
            if any(
                isinstance(status, (RunnerFailed, RunnerShutdown, RunnerShuttingDown))
                for status in statuses
            ):
                return Progress(state="failed", instance_id=reference)
        return Progress(
            state="starting" if time.monotonic() - began < 300 else "failed",
            instance_id=reference,
        )
